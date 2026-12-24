#!/usr/bin/env python3
"""Round-3b GPU 0:
  1) Second Multi-Class Satellite Task: NWPU-RESISC45 5-Class Localized Targets
     (airplane, baseball_diamond, bridge, ship, storage_tank — native 256x256 RGB satellite imagery).
     Evaluates unmodified 5,096 B StagedBNN + 3-seed Global DPS under both standard full-image
     and mask-aware 5-class YOLO11n-cls receivers (offline 5/10/20/40/100% + C network replay).
  2) Aligned Multi-Tile-Size Comparison (8x8, 16x16, 32x32) with rng(1730) shuffled stream
     and 2-seed Global DPS teacher ensemble.
"""
import copy
import csv
import ctypes as C
import io
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path('/tmp/round3_gpu/work')
OUT = ROOT / 'runs/round3b/gpu0'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'scripts'))

from fire_occlusion_experiment import data, metrics
from fire_occlusion_models import teacher_model, logits
from tile_training_primitives import (
    StagedBNN, GlobalScorer, score_image,
    normalized_scores, PerturbedMask, apply_mask, rank_distribution, distill_loss,
)

PILOT = ROOT / 'reference/results/issue-1/fire-occlusion-pilot-20261005-v1'
RESISC_DIR = ROOT / 'runs/round3/resisc45'
CURVES = ROOT / 'reference/results/issue-1/tile-threshold-curve-20261008-v2/artifacts'
RESNET = ROOT / 'runs/major-revision/stage2_ml/upstream/resnet18-f37072fd.pth'
YOLO_PRE = ROOT / 'runs/major-revision/retrain_sen2fire_swir_v2/yolo11n-cls.pt'
DEVICE = 'cuda:0'

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False

# Five localized satellite target classes in NWPU-RESISC45 (native 256x256):
TARGET_CLASSES = [0, 2, 5, 36, 40]  # airplane, baseball_diamond, bridge, ship, storage_tank
CLASS_NAMES = ['airplane', 'baseball_diamond', 'bridge', 'ship', 'storage_tank']


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def d4_aug(im, rng):
    out = np.empty_like(im)
    for i, x in enumerate(im):
        x = np.rot90(x, int(rng.integers(4)), axes=(0, 1))
        if rng.random() < 0.5: x = x[:, ::-1]
        if rng.random() < 0.5: x = x[::-1]
        out[i] = x
    return out


def black_fill(im, mask, tile_size=16):
    g = 256 // tile_size
    return im * mask.reshape(-1, g, g).repeat(tile_size, 1).repeat(tile_size, 2)[..., None]


def top_mask(scores, keep):
    m = np.zeros(scores.shape, dtype=bool)
    k = max(1, int(np.ceil(scores.shape[1] * keep)))
    ix = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    np.put_along_axis(m, ix, True, axis=1)
    return m


def multiclass_metrics(y, probs, n_classes=5):
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        f1s.append(2 * p * r / max(1e-12, p + r))
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
    return dict(accuracy=acc, macro_f1=float(np.mean(f1s)), ce=float((-np.log(p_true)).mean()))


def binary_metrics(y, p):
    m = metrics(y, p)
    ce_vec = -np.log(np.clip(np.where(y == 1, p, 1.0 - p), 1e-7, 1.0))
    return {**m, 'ce': float(ce_vec.mean()), 'balanced_ce': float(np.mean([ce_vec[y == c].mean() for c in (0, 1)]))}


def make_yolo(n_classes):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel
    m = YOLO(str(YOLO_PRE), verbose=False).model
    ClassificationModel.reshape_outputs(m, n_classes)
    return m.float().to(DEVICE)


@torch.inference_mode()
def infer_probs(model, im, mask=None, n_classes=5, tile_size=16):
    model.eval(); out = []
    for j in range(0, len(im), 64):
        x = im[j:j + 64]
        if mask is not None:
            x = black_fill(x, mask[j:j + 64], tile_size)
        t = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
        p = logits(model, t).softmax(1).cpu().numpy()
        out.append(p[:, 1] if n_classes == 2 else p)
    return np.concatenate(out)


@torch.inference_mode()
def score_all(model, kind, im):
    model.eval(); out = []
    for j in range(0, len(im), 16):
        t = torch.from_numpy(im[j:j + 16].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
        a = torch.ones((len(t), 256), device=DEVICE, dtype=torch.bool)
        out.append(score_image(model, kind, t, a).cpu().numpy())
    return np.concatenate(out)


class ReplayR3:
    MODES = dict(curve=0, fixed=1, ordinary=2, pushout=3, aifo=4, packs=5, adaptive_smooth=6, adaptive_pushout=7)

    def __init__(self):
        l = self.l = C.CDLL(str(ROOT / 'build/node_period_replay_r3.so'))
        u = C.c_uint64; p = C.c_void_p
        l.r3_deadline_drop.argtypes = [C.c_int]
        l.r3_queue_override.argtypes = [u]
        l.r3_smooth_params.argtypes = [C.c_double, C.c_double, C.c_double]
        l.r3_tile_geometry.argtypes = [C.c_uint, C.c_uint]
        l.r3_set_delay.argtypes = [u]
        l.r3_extra.argtypes = [p]
        l.r3_reset.argtypes = [C.c_uint, p, u, u, C.c_int, C.c_uint16, p, p]
        l.r3_finish.argtypes = [u, p, p, p, p, p, p]
        l.r3_run_packets.argtypes = [C.c_uint, p, p, p, p, C.c_uint, p, p, C.c_uint, p, p]

    def run(self, scores, cost_ns_scalar, policy, seed, curve_seed, queue_bytes=0,
            tiles_per_obj=256, frame_bytes=974):
        n = len(scores)
        mode = self.MODES[policy]
        curve = json.loads((CURVES / f'curve-{curve_seed}.json').read_text())
        starts = np.arange(n, dtype=np.uint64) * 10**9
        logs = np.log2(np.asarray(curve['capacities'], np.float64))
        tau = np.asarray(curve['thresholds'], np.uint16)
        rates = (2500000, 1000000, 500000, 200000, 2500000)
        finish = n * 10**9
        pt = np.r_[np.uint64(0), np.arange(127 * 1000000, finish + 1, 4000 * 1000000, dtype=np.uint64)]
        pr = np.asarray([rates[0]] + [rates[i % len(rates)] for i in range(1, len(pt))], np.uint64)

        self.l.r3_tile_geometry(tiles_per_obj, frame_bytes)
        self.l.r3_smooth_params(1.0, 0.25, 0.75)
        self.l.r3_deadline_drop(0)
        self.l.r3_queue_override(queue_bytes)
        self.l.r3_set_delay(20000000)
        self.l.r3_reset(n, starts.ctypes.data, int(pr[0]), seed, mode, 750,
                        logs.ctypes.data, tau.ctypes.data)

        spacing_ns = max(1, int(256000000 // tiles_per_obj))
        releases = starts[:, None] + np.arange(tiles_per_obj, dtype=np.uint64) * spacing_ns
        costs = np.full((n, tiles_per_obj), 0 if mode == 2 else int(cost_ns_scalar), dtype=np.uint64)
        cumulative = np.cumsum(costs, dtype=np.uint64).ravel()
        previous = np.r_[np.uint64(0), cumulative[:-1]]
        ready = cumulative + np.maximum.accumulate(
            releases.ravel().astype(np.int64) - previous.astype(np.int64)).astype(np.uint64)
        obj_ids = np.repeat(np.arange(n, dtype=np.uint32), tiles_per_obj)
        tile_ids = np.tile(np.arange(tiles_per_obj, dtype=np.uint32), n)
        sc_flat = np.ascontiguousarray(scores.ravel(), dtype=np.uint16)

        ct = np.arange(17000000, finish + 1, 200000000, dtype=np.uint64) if mode in (0, 6, 7) else np.zeros(0, np.uint64)
        ix = np.searchsorted(pt, ct, side='right') - 1
        obs = pr[ix].astype(np.uint64)
        self.l.r3_run_packets(
            sc_flat.size, obj_ids.ctypes.data, tile_ids.ctypes.data,
            ready.ctypes.data, sc_flat.ctypes.data,
            len(pt), pt.ctypes.data, pr.ctypes.data,
            len(ct), ct.ctypes.data, obs.ctypes.data,
        )
        mask = np.zeros((n, tiles_per_obj), np.uint8)
        rx = np.zeros((n, tiles_per_obj), np.uint64)
        wait = np.zeros((n, tiles_per_obj), np.uint64)
        why = np.zeros((n, tiles_per_obj), np.uint8)
        stats = np.zeros(9, np.uint64)
        pressure = C.c_double()
        self.l.r3_finish(finish, mask.ctypes.data, rx.ctypes.data, wait.ctypes.data,
                         why.ctypes.data, stats.ctypes.data, C.byref(pressure))
        on = mask.astype(bool)
        tx = rx > 0
        e2e = (rx[tx].astype(np.int64) - releases[tx].astype(np.int64)) / 1e6 if tx.any() else np.array([0.0])
        return on, dict(
            delivery_pct=100.0 * float(on.mean()),
            excess_queue=pressure.value / 0.75,
            e2e_delay_p95_ms=float(np.quantile(e2e, 0.95)),
        )


def load_resisc5(path):
    tbl = pq.read_table(path)
    lbl = tbl['label'].to_numpy()
    keep = np.isin(lbl, TARGET_CLASSES)
    idx = np.flatnonzero(keep)
    img_col = tbl['image'].to_pylist()
    remap = {c: i for i, c in enumerate(TARGET_CLASSES)}
    imgs = np.empty((len(idx), 256, 256, 3), dtype=np.uint8)
    ys = np.empty(len(idx), dtype=np.int64)
    for k, i in enumerate(idx):
        with Image.open(io.BytesIO(img_col[i]['bytes'])) as pil:
            im = pil.convert('RGB')
            if im.size != (256, 256):
                im = im.resize((256, 256), Image.Resampling.BILINEAR)
            imgs[k] = np.asarray(im, dtype=np.uint8)
        ys[k] = remap[int(lbl[i])]
    return imgs, ys


def run_resisc5_experiment(sim):
    print('[RESISC5] Loading NWPU-RESISC45 5-class localized satellite targets...', flush=True)
    t0 = time.monotonic()
    tr_im, tr_y = load_resisc5(RESISC_DIR / 'train.parquet')
    va_im, va_y = load_resisc5(RESISC_DIR / 'validation.parquet')
    te_im, te_y = load_resisc5(RESISC_DIR / 'test.parquet')
    # Deterministic interleaved order for test stream
    perm = np.random.default_rng(1730).permutation(len(te_im))
    te_im, te_y = te_im[perm], te_y[perm]
    print(f'[RESISC5] Loaded native 256x256: train={len(tr_im)}, val={len(va_im)}, test={len(te_im)} in {time.monotonic()-t0:.1f}s', flush=True)

    results = {}
    # Run BOTH standard full-image receiver (exact mirror of main fire protocol) and mask-aware receiver
    for recv_mode in ('standard', 'masked'):
        tm = time.monotonic()
        print(f'  [RESISC5] === Receiver mode: {recv_mode} ===', flush=True)
        set_seed(22)
        recv = make_yolo(5)
        opt = torch.optim.AdamW(recv.parameters(), lr=3e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
        scaler = torch.amp.GradScaler('cuda')
        best_v = float('inf'); best_r = None
        vrng = np.random.default_rng(9501)
        va_m20 = np.stack([np.isin(np.arange(256), vrng.permutation(256)[:52]) for _ in range(len(va_im))])
        for ep in range(1, 26):
            recv.train(); rng = np.random.default_rng(5100 + ep)
            order = rng.permutation(len(tr_im))
            for j in range(0, len(order), 64):
                ix = order[j:j + 64]
                bim = d4_aug(tr_im[ix], rng)
                if recv_mode == 'masked':
                    mb = np.ones((len(ix), 256), dtype=bool)
                    for b_i in range(len(ix)):
                        if rng.random() < 0.35:
                            r = rng.choice([0.10, 0.20, 0.40, 0.60, 0.80])
                            mb[b_i] = False; mb[b_i, rng.permutation(256)[:int(np.ceil(256 * r))]] = True
                    bim = black_fill(bim, mb)
                x = torch.from_numpy(bim.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.cross_entropy(logits(recv, x), torch.from_numpy(tr_y[ix]).to(DEVICE), label_smoothing=0.05)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            vc = multiclass_metrics(va_y, infer_probs(recv, va_im, None, 5))['ce']
            score_v = vc if recv_mode == 'standard' else 0.5 * (vc + multiclass_metrics(va_y, infer_probs(recv, va_im, va_m20, 5))['ce'])
            if score_v < best_v:
                best_v = score_v; best_r = copy.deepcopy(recv.state_dict())
        recv.load_state_dict(best_r); recv.eval()
        for p in recv.parameters(): p.requires_grad_(False)
        full_m = multiclass_metrics(te_y, infer_probs(recv, te_im, None, 5))
        print(f'  [RESISC5-{recv_mode}] Full-image test: acc={full_m["accuracy"]*100:.2f}% macro_f1={full_m["macro_f1"]*100:.2f}% ce={full_m["ce"]:.4f}', flush=True)

        # 3-seed Global DPS teacher ensemble (matching main visible-light pipeline!)
        q_list = []; te_gs_list = []
        for sd in (11, 22, 33):
            set_seed(sd)
            g = GlobalScorer(RESNET).to(DEVICE)
            opt = torch.optim.AdamW(g.parameters(), lr=1e-4, weight_decay=0.1)
            best_g = float('inf'); best_gs = None
            for ep in range(1, 16):
                g.train(); rng = np.random.default_rng(6000 + sd * 30 + ep)
                order = rng.permutation(len(tr_im))
                sigma = 0.05 - 0.045 * (ep - 1) / 14.0
                for j in range(0, len(order), 16):
                    ix = order[j:j + 16]
                    x = torch.from_numpy(d4_aug(tr_im[ix], rng).transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                    a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
                    opt.zero_grad(set_to_none=True)
                    s = normalized_scores(score_image(g, 'global', x, a), a)
                    mask = PerturbedMask.apply(s, a, torch.full((len(ix),), 25, device=DEVICE, dtype=torch.long), sigma, 300)
                    loss = F.cross_entropy(logits(recv, apply_mask(x, mask)), torch.from_numpy(tr_y[ix]).to(DEVICE))
                    loss.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 0.1); opt.step()
                vs = score_all(g, 'global', va_im)
                vce = multiclass_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10), 5))['ce']
                if vce < best_g:
                    best_g = vce; best_gs = copy.deepcopy(g.state_dict())
            g.load_state_dict(best_gs); g.eval()
            tr_gs = score_all(g, 'global', tr_im)
            q_list.append(rank_distribution(tr_gs, np.ones(tr_gs.shape, dtype=bool)))
            te_gs_list.append(rank_distribution(score_all(g, 'global', te_im), np.ones((len(te_im), 256), dtype=bool)))
            del g; torch.cuda.empty_cache()
        q_tgt = np.mean(q_list, axis=0)
        te_gs = np.mean(te_gs_list, axis=0)

        # Unmodified 3,697-param / 5,096 B StagedBNN (25 float + 25 binary epochs)
        set_seed(22); bnn = StagedBNN().to(DEVICE)
        best_b = float('inf'); best_bs = None
        for ep in range(1, 51):
            if ep in (1, 26):
                opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
            bnn.binary_weights = ep > 25; bnn.train()
            order = np.random.default_rng(7000 + ep).permutation(len(tr_im))
            for j in range(0, len(order), 16):
                ix = order[j:j + 16]
                x = torch.from_numpy(tr_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
                opt.zero_grad(set_to_none=True)
                loss = distill_loss(score_image(bnn, 'local-bnn', x, a), a, torch.from_numpy(q_tgt[ix]).to(DEVICE))
                loss.backward(); opt.step()
                with torch.no_grad():
                    bnn.conv1.weight.clamp_(-1, 1); bnn.conv2.weight.clamp_(-1, 1)
            if ep > 25:
                vs = score_all(bnn, 'local-bnn', va_im)
                vce = multiclass_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10), 5))['ce']
                if vce < best_b:
                    best_b = vce; best_bs = copy.deepcopy(bnn.state_dict())
        bnn.load_state_dict(best_bs); bnn.binary_weights = True; bnn.eval()

        cdf = np.sort(score_all(bnn, 'local-bnn', tr_im).ravel())
        te_u16 = np.clip(1000 * np.searchsorted(cdf, score_all(bnn, 'local-bnn', te_im), side='right') // len(cdf), 0, 1000).astype(np.uint16)

        off_rows = []
        for keep in (0.05, 0.10, 0.20, 0.40, 1.00):
            if keep == 1.00:
                off_rows.append(dict(keep=keep, method='Full', **full_m)); continue
            bm = top_mask(te_u16.astype(np.float32), keep)
            gm = top_mask(te_gs, keep)
            rng = np.random.default_rng(10001 + int(keep * 100))
            rm = np.zeros_like(bm); k = int(np.ceil(256 * keep))
            for i in range(len(te_im)): rm[i, rng.permutation(256)[:k]] = True
            for name, marr in (('BNN', bm), ('Global-DPS', gm), ('Random', rm)):
                mm = multiclass_metrics(te_y, infer_probs(recv, te_im, marr, 5))
                off_rows.append(dict(keep=keep, method=name, **mm))
                print(f'  [RESISC5-{recv_mode}] keep={int(keep*100):2d}% {name:10s}: acc={mm["accuracy"]*100:5.2f}% f1={mm["macro_f1"]*100:5.2f}% ce={mm["ce"]:.4f}', flush=True)

        net_rows = []
        for qb in (65536, 131072, 0):
            for pol in ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'aifo', 'packs', 'pushout', 'adaptive_pushout'):
                accs, f1s, ces, exqs, dels, p95s = [], [], [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on, summ = sim.run(te_u16, 16000, pol, sd, (11, 22, 33)[b], queue_bytes=qb)
                    mm = multiclass_metrics(te_y, infer_probs(recv, te_im, on, 5))
                    accs.append(mm['accuracy']); f1s.append(mm['macro_f1']); ces.append(mm['ce'])
                    exqs.append(summ['excess_queue']); dels.append(summ['delivery_pct']); p95s.append(summ['e2e_delay_p95_ms'])
                row = dict(
                    queue_bytes=qb, policy=pol,
                    accuracy=float(np.mean(accs)), macro_f1=float(np.mean(f1s)),
                    ce=float(np.mean(ces)), excess_queue=float(np.mean(exqs)),
                    J=float(np.mean(ces) + np.mean(exqs)),
                    delivery_pct=float(np.mean(dels)), e2e_delay_p95_ms=float(np.mean(p95s)),
                )
                net_rows.append(row)
                if qb in (131072, 0) and pol in ('ordinary', 'fixed', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                    print(f'  [RESISC5-{recv_mode}-NET] q={qb:6d} {pol:16s} | acc={row["accuracy"]*100:5.2f}% f1={row["macro_f1"]*100:5.2f}% ce={row["ce"]:.4f} exq={row["excess_queue"]:.4f} J={row["J"]:.4f}', flush=True)

        results[recv_mode] = dict(full_test=full_m, offline=off_rows, network=net_rows)
        save_csv(OUT / f'resisc5_{recv_mode}_offline.csv', off_rows)
        save_csv(OUT / f'resisc5_{recv_mode}_network.csv', net_rows)
        del recv, bnn; torch.cuda.empty_cache()
        print(f'  [RESISC5-{recv_mode}] finished in {time.monotonic()-tm:.1f}s', flush=True)

    save_json(OUT / 'resisc5_all.json', dict(classes=CLASS_NAMES, results=results))


class MultiSizeGlobalScorer(nn.Module):
    def __init__(self, weights, grid_size):
        super().__init__()
        self.grid_size = grid_size
        base = resnet18(weights=None)
        base.load_state_dict(torch.load(weights, weights_only=True))
        self.body = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2)
        self.head = nn.Conv2d(128, 1, 3, padding=1)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        in_sz = self.grid_size * 8
        low = F.interpolate(x, size=(in_sz, in_sz), mode='bilinear', align_corners=False) if x.shape[-1] != in_sz else x
        return self.head(self.body((low - self.mean) / self.std)).flatten(1)


def active_grid_for_size(images, tile_size):
    g = 256 // tile_size
    return (images.reshape(len(images), g, tile_size, g, tile_size, 3).max(axis=(2, 4, 5)) > 0).reshape(len(images), g * g)


def score_bnn_multisize(model, x, active_b, tile_size):
    g = 256 // tile_size; m_tiles = g * g
    tiles = x.reshape(-1, 3, g, tile_size, g, tile_size).permute(0, 2, 4, 1, 3, 5).reshape(-1, m_tiles, 3, tile_size, tile_size)
    sel = tiles[active_b]; outs = []
    for j in range(0, len(sel), 4096):
        outs.append(model(sel[j:j + 4096]))
    s = torch.cat(outs, dim=0)
    out = torch.zeros(active_b.shape, device=x.device, dtype=s.dtype)
    return out.masked_scatter(active_b, s)


def apply_mask_multisize(x, mask, tile_size):
    g = 256 // tile_size
    return (x * mask.reshape(-1, 1, g, g).repeat_interleave(tile_size, 2).repeat_interleave(tile_size, 3)).contiguous()


def run_aligned_tile_sizes(sim):
    print('[TILES-ALIGNED] Running rng(1730)-aligned 2-seed tile-size comparison (8x8, 16x16, 32x32)...', flush=True)
    _, images, _, y, splits = data(PILOT)
    receiver = teacher_model().to(DEVICE).eval()
    receiver.load_state_dict(torch.load(PILOT / 'artifacts/teacher.pt', weights_only=True, map_location=DEVICE)['state_dict'])
    receiver.fuse(verbose=False)

    tr_im, tr_y = images[splits['train']], y[splits['train']]
    va_im, va_y = images[splits['val']], y[splits['val']]
    order = np.random.default_rng(1730).permutation(len(splits['test']))
    te_ids = splits['test'][order]
    te_im, te_y = images[te_ids], y[te_ids]

    geom_cfg = {
        8: dict(frags=1, frame_b=398, frames_per_img=1024),
        16: dict(frags=1, frame_b=974, frames_per_img=256),
        32: dict(frags=3, frame_b=1230, frames_per_img=192),
    }
    off_rows, net_rows = [], []

    for ts in (8, 16, 32):
        t0 = time.monotonic()
        g = 256 // ts; m_tiles = g * g; cfg = geom_cfg[ts]
        act_tr = active_grid_for_size(tr_im, ts)
        act_va = active_grid_for_size(va_im, ts)
        act_te = active_grid_for_size(te_im, ts)

        q_list = []
        for sd in (11, 22):
            set_seed(sd); teacher = MultiSizeGlobalScorer(RESNET, g).to(DEVICE)
            opt = torch.optim.AdamW(teacher.parameters(), lr=1e-4, weight_decay=0.1)
            best_v = float('inf'); best_ts = None
            for ep in range(1, 21):
                teacher.train(); rng = np.random.default_rng(sd * 100 + ep)
                ord_tr = rng.permutation(len(tr_im)); sigma = 0.05 - 0.045 * (ep - 1) / 19.0
                n_pert = 200 if ts == 8 else 350; bs = 8 if ts == 8 else 16
                for j in range(0, len(ord_tr), bs):
                    ix = ord_tr[j:j + bs]
                    x = torch.from_numpy(tr_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                    a = torch.from_numpy(act_tr[ix]).to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    s = normalized_scores(teacher(x), a)
                    k = torch.clamp((a.sum(1) * 0.10).floor().long(), min=1)
                    mask = PerturbedMask.apply(s, a, k, sigma, n_pert)
                    loss = F.cross_entropy(logits(receiver, apply_mask_multisize(x, mask, ts)), torch.from_numpy(tr_y[ix]).to(DEVICE))
                    loss.backward(); torch.nn.utils.clip_grad_norm_(teacher.parameters(), 0.1); opt.step()
                teacher.eval()
                with torch.inference_mode():
                    vs = np.concatenate([teacher(torch.from_numpy(va_im[j:j+32].transpose(0,3,1,2).copy()).to(DEVICE).float()/255.0).cpu().numpy() for j in range(0, len(va_im), 32)])
                vm = np.zeros_like(act_va, bool)
                for i in range(len(va_im)):
                    c = np.flatnonzero(act_va[i])
                    vm[i, c[np.argsort(-vs[i, c], kind='stable')[:max(1, int(np.floor(0.10 * len(c))))]]] = True
                vbce = binary_metrics(va_y, infer_probs(receiver, va_im, vm, 2, ts))['balanced_ce']
                if vbce < best_v: best_v = vbce; best_ts = copy.deepcopy(teacher.state_dict())
            teacher.load_state_dict(best_ts); teacher.eval()
            with torch.inference_mode():
                trs = np.concatenate([teacher(torch.from_numpy(tr_im[j:j+32].transpose(0,3,1,2).copy()).to(DEVICE).float()/255.0).cpu().numpy() for j in range(0, len(tr_im), 32)])
            q_list.append(rank_distribution(trs, act_tr))
            del teacher; torch.cuda.empty_cache()
        q_tgt = np.mean(q_list, axis=0)

        set_seed(22); bnn = StagedBNN().to(DEVICE)
        best_bv = float('inf'); best_bs = None
        for ep in range(1, 41):
            if ep in (1, 21): opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
            bnn.binary_weights = ep > 20; bnn.train()
            ord_tr = np.random.default_rng(22000 + ep).permutation(len(tr_im)); bs = 8 if ts == 8 else 16
            for j in range(0, len(ord_tr), bs):
                ix = ord_tr[j:j + bs]
                x = torch.from_numpy(tr_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.from_numpy(act_tr[ix]).to(DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = distill_loss(score_bnn_multisize(bnn, x, a, ts), a, torch.from_numpy(q_tgt[ix]).to(DEVICE))
                loss.backward(); opt.step()
                with torch.no_grad(): bnn.conv1.weight.clamp_(-1, 1); bnn.conv2.weight.clamp_(-1, 1)
            if ep > 20:
                bnn.eval()
                with torch.inference_mode():
                    vs = np.concatenate([score_bnn_multisize(bnn, torch.from_numpy(va_im[j:j+16].transpose(0,3,1,2).copy()).to(DEVICE).float()/255.0, torch.from_numpy(act_va[j:j+16]).to(DEVICE), ts).cpu().numpy() for j in range(0, len(va_im), 16)])
                vm = np.zeros_like(act_va, bool)
                for i in range(len(va_im)):
                    c = np.flatnonzero(act_va[i])
                    vm[i, c[np.argsort(-vs[i, c], kind='stable')[:max(1, int(np.floor(0.10 * len(c))))]]] = True
                vbce = binary_metrics(va_y, infer_probs(receiver, va_im, vm, 2, ts))['balanced_ce']
                if vbce < best_bv: best_bv = vbce; best_bs = copy.deepcopy(bnn.state_dict())
        bnn.load_state_dict(best_bs); bnn.binary_weights = True; bnn.eval()

        with torch.inference_mode():
            tr_raw = np.concatenate([score_bnn_multisize(bnn, torch.from_numpy(tr_im[j:j+16].transpose(0,3,1,2).copy()).to(DEVICE).float()/255.0, torch.from_numpy(act_tr[j:j+16]).to(DEVICE), ts).cpu().numpy() for j in range(0, len(tr_im), 16)])
            te_raw = np.concatenate([score_bnn_multisize(bnn, torch.from_numpy(te_im[j:j+16].transpose(0,3,1,2).copy()).to(DEVICE).float()/255.0, torch.from_numpy(act_te[j:j+16]).to(DEVICE), ts).cpu().numpy() for j in range(0, len(te_im), 16)])
        cdf = np.sort(tr_raw[act_tr])
        te_u16 = np.clip(1000 * np.searchsorted(cdf, te_raw, side='right') // len(cdf), 0, 1000).astype(np.uint16)
        te_u16[~act_te] = 0

        for keep in (0.05, 0.10, 0.20):
            bm = np.zeros_like(act_te, bool)
            for i in range(len(te_im)):
                c = np.flatnonzero(act_te[i])
                bm[i, c[np.argsort(-te_u16[i, c].astype(np.int32), kind='stable')[:max(1, int(np.floor(keep * len(c))))]]] = True
            mm = binary_metrics(te_y, infer_probs(receiver, te_im, bm, 2, ts))
            off_rows.append(dict(tile_size=ts, keep=keep, **mm))

        native_tile_ns = int(round(16000 * (ts * ts) / (16 * 16)))
        net_scores = te_u16 if cfg['frags'] == 1 else np.repeat(te_u16, cfg['frags'], axis=1)
        frame_cost_ns = native_tile_ns // cfg['frags']
        for qb in (0, 131072):
            for pol in ('ordinary', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                accs, recs, bces, exqs = [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on_f, summ = sim.run(net_scores, frame_cost_ns, pol, sd, (11, 22, 33)[b], queue_bytes=qb,
                                         tiles_per_obj=cfg['frames_per_img'], frame_bytes=cfg['frame_b'])
                    tmask = on_f if cfg['frags'] == 1 else on_f.reshape(len(te_im), m_tiles, cfg['frags']).all(axis=2)
                    mm = binary_metrics(te_y, infer_probs(receiver, te_im, tmask, 2, ts))
                    accs.append(mm['accuracy']); recs.append(mm['fire_recall']); bces.append(mm['balanced_ce']); exqs.append(summ['excess_queue'])
                row = dict(tile_size=ts, queue_bytes=qb, policy=pol, accuracy=float(np.mean(accs)),
                           fire_recall=float(np.mean(recs)), balanced_ce=float(np.mean(bces)),
                           excess_queue=float(np.mean(exqs)), J=float(np.mean(bces) + np.mean(exqs)))
                net_rows.append(row)
                print(f'  [TILES] {ts:2d}x{ts:2d} q={qb:6d} {pol:16s} | acc={row["accuracy"]*100:5.2f}% rec={row["fire_recall"]*100:5.2f}% bce={row["balanced_ce"]:.4f} J={row["J"]:.4f}', flush=True)
        print(f'  [TILES] {ts}x{ts} finished in {time.monotonic()-t0:.1f}s', flush=True)

    save_csv(OUT / 'tiles_aligned_offline.csv', off_rows)
    save_csv(OUT / 'tiles_aligned_network.csv', net_rows)
    save_json(OUT / 'tiles_aligned.json', dict(offline=off_rows, network=net_rows))


def main():
    t0 = time.monotonic()
    sim = ReplayR3()
    run_resisc5_experiment(sim)
    run_aligned_tile_sizes(sim)
    print(f'[GPU0 ROUND3B DONE] {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
