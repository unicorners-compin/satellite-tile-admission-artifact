#!/usr/bin/env python3
"""Round-3 GPU 1 Experiments:
  C1 (R3 #8 & #9): Sen2Fire 4-Scene Leave-One-Scene-Out (LOSO) with Mask-Aware YOLO11n-cls
                   + Paired 5,096 B BNN + Offline & C Network Replay + Non-Overlapping Patch Audit.
  C2 (R3 #7):      Second Task — EuroSAT Sentinel-2 10-Class Land-Cover Classification
                   (Mask-Aware 10-Class YOLO11n-cls + Global DPS + Unmodified 5,096 B BNN + C Network Replay).
"""
import copy
import csv
import ctypes as C
import io
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path('/tmp/round3_gpu/work')
OUT = ROOT / 'runs/round3/gpu1'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'scripts'))

from fire_occlusion_experiment import metrics
from fire_occlusion_models import teacher_model, logits
from tile_training_primitives import (
    StagedBNN, PacketScorer, GlobalScorer, score_image,
    normalized_scores, PerturbedMask, apply_mask, rank_distribution, distill_loss,
)

SEN2_DIR = ROOT / 'runs/major-revision/stage2_sen2fire_swir'
EUROSAT_DIR = ROOT / 'runs/round3/eurosat'
CURVES = ROOT / 'reference/results/issue-1/tile-threshold-curve-20261008-v2/artifacts'
RESNET = ROOT / 'runs/major-revision/stage2_ml/upstream/resnet18-f37072fd.pth'
YOLO_PRE = ROOT / 'runs/major-revision/retrain_sen2fire_swir_v2/yolo11n-cls.pt'
DEVICE = 'cuda:0'  # Physical GPU 1 via CUDA_VISIBLE_DEVICES=1

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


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


def binary_metrics(y, p):
    m = metrics(y, p)
    pred = p >= 0.5
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    ce_vec = -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1.0))
    return {
        **m,
        'precision': float(prec),
        'f1': float(f1),
        'ce': float(ce_vec.mean()),
        'balanced_ce': float(np.mean([ce_vec[y == c].mean() for c in (0, 1)])),
    }


def multiclass_metrics(y, probs, n_classes=10):
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1s.append(2 * p * r / max(1e-12, p + r))
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0)
    ce = float((-np.log(p_true)).mean())
    return dict(accuracy=acc, macro_f1=float(np.mean(f1s)), ce=ce)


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

    def run(self, scores, policy, seed, curve_seed, queue_bytes=0):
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

        self.l.r3_tile_geometry(256, 974)
        self.l.r3_smooth_params(1.0, 0.25, 0.75)
        self.l.r3_deadline_drop(0)
        self.l.r3_queue_override(queue_bytes)
        self.l.r3_set_delay(20000000)
        self.l.r3_reset(n, starts.ctypes.data, int(pr[0]), seed, mode, 750,
                        logs.ctypes.data, tau.ctypes.data)

        releases = starts[:, None] + np.arange(256, dtype=np.uint64) * 1000000
        costs = np.full((n, 256), 0 if mode == 2 else 16000, dtype=np.uint64)
        cumulative = np.cumsum(costs, dtype=np.uint64).ravel()
        previous = np.r_[np.uint64(0), cumulative[:-1]]
        ready = cumulative + np.maximum.accumulate(
            releases.ravel().astype(np.int64) - previous.astype(np.int64)).astype(np.uint64)
        obj_ids = np.repeat(np.arange(n, dtype=np.uint32), 256)
        tile_ids = np.tile(np.arange(256, dtype=np.uint32), n)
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
        mask = np.zeros((n, 256), np.uint8)
        rx = np.zeros((n, 256), np.uint64)
        wait = np.zeros((n, 256), np.uint64)
        why = np.zeros((n, 256), np.uint8)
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


def d4_aug(im, rng):
    out = np.empty_like(im)
    for i, x in enumerate(im):
        x = np.rot90(x, int(rng.integers(4)), axes=(0, 1))
        if rng.random() < 0.5: x = x[:, ::-1]
        if rng.random() < 0.5: x = x[::-1]
        out[i] = x
    return out


def black_fill(im, mask):
    return im * mask.reshape(-1, 16, 16).repeat(16, 1).repeat(16, 2)[..., None]


def top_mask(scores, keep):
    m = np.zeros(scores.shape, dtype=bool)
    k = max(1, int(np.ceil(scores.shape[1] * keep)))
    ix = np.argsort(-scores, axis=1, kind='stable')[:, :k]
    np.put_along_axis(m, ix, True, axis=1)
    return m


@torch.inference_mode()
def infer_probs(model, im, mask=None, n_classes=2):
    model.eval(); out = []
    for j in range(0, len(im), 64):
        x = im[j:j + 64]
        if mask is not None:
            x = black_fill(x, mask[j:j + 64])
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


def make_yolo_classifier(n_classes, init_path):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel
    model = YOLO(str(init_path), verbose=False).model
    ClassificationModel.reshape_outputs(model, n_classes)
    return model.float().to(DEVICE)


def run_exp_c1_sen2fire_loso(sim):
    print('[C1] Starting Sen2Fire 4-Scene LOSO + Mask-Aware Receiver + Paired BNN (R3 #8 & #9)...', flush=True)
    samples = json.loads((SEN2_DIR / 'sen2fire-samples.json').read_text())
    with np.load(SEN2_DIR / 'sen2fire-canvases.npz') as z:
        all_im = z['images']; all_y = z['labels']
    scenes = np.array([r['scene'] for r in samples])
    # Parse patch grid coordinates (row, col) to build a spatially non-overlapping stride-2 subset!
    coords = []
    for r in samples:
        m = re.search(r'patch_(\d+)_(\d+)', r['member'])
        coords.append((int(m.group(1)), int(m.group(2))) if m else (0, 0))
    non_overlap = np.array([(rc[0] % 2 == 0 and rc[1] % 2 == 0) for rc in coords], dtype=bool)

    # 4 LOSO folds: (test_scene, val_scene, train_scenes)
    folds = [
        (4, 3, [1, 2]),
        (3, 4, [1, 2]),
        (2, 1, [3, 4]),
        (1, 2, [3, 4]),
    ]

    offline_rows = []
    nonoverlap_rows = []
    net_rows = []

    for test_sc, val_sc, tr_scs in folds:
        t0 = time.monotonic()
        tr_idx = np.flatnonzero(np.isin(scenes, tr_scs))
        va_idx = np.flatnonzero(scenes == val_sc)
        te_idx = np.flatnonzero(scenes == test_sc)
        tr_im, tr_y = all_im[tr_idx], all_y[tr_idx]
        va_im, va_y = all_im[va_idx], all_y[va_idx]
        te_im, te_y = all_im[te_idx], all_y[te_idx]
        te_no_mask = non_overlap[te_idx]
        print(f'  [C1] Fold test=Scene {test_sc} (n={len(te_idx)}, fire={int(te_y.sum())}, non_overlap={int(te_no_mask.sum())}), val=Scene {val_sc}, train={tr_scs}', flush=True)

        # 1) Mask-aware YOLO11n-cls receiver (20 epochs, class-weighted CE, 60% masked views)
        set_seed(22 + test_sc)
        recv = make_yolo_classifier(2, YOLO_PRE)
        counts = np.bincount(tr_y, minlength=2)
        cw = torch.tensor(len(tr_y) / (2.0 * np.maximum(1, counts)), device=DEVICE, dtype=torch.float32)
        opt = torch.optim.AdamW(recv.parameters(), lr=1e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
        scaler = torch.amp.GradScaler('cuda')
        vrng = np.random.default_rng(700 + test_sc)
        va_rnd_masks = {r: np.stack([np.isin(np.arange(256), vrng.permutation(256)[:int(np.ceil(256 * r))])
                                     for _ in range(len(va_im))]) for r in (0.10, 0.20, 0.40)}
        best_v = float('inf'); best_r_state = None
        for ep in range(1, 21):
            recv.train()
            rng = np.random.default_rng(1000 * test_sc + ep)
            order = rng.permutation(len(tr_im))
            for j in range(0, len(order), 64):
                ix = order[j:j + 64]
                batch_im = d4_aug(tr_im[ix], rng)
                # Mask 60% of training images with random tile retention ratios so black-fill never triggers false positives!
                m_batch = np.ones((len(ix), 256), dtype=bool)
                for b_i in range(len(ix)):
                    if rng.random() < 0.60:
                        r = rng.choice([0.05, 0.10, 0.20, 0.40, 0.60, 0.80])
                        m_batch[b_i] = False
                        m_batch[b_i, rng.permutation(256)[:int(np.ceil(256 * r))]] = True
                batch_im = black_fill(batch_im, m_batch)
                x = torch.from_numpy(batch_im.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.cross_entropy(logits(recv, x), torch.from_numpy(tr_y[ix]).to(DEVICE), weight=cw, label_smoothing=0.03)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            # Validation on clean + masked views
            v_losses = [binary_metrics(va_y, infer_probs(recv, va_im))['balanced_ce']]
            for r, vm in va_rnd_masks.items():
                v_losses.append(binary_metrics(va_y, infer_probs(recv, va_im, vm))['balanced_ce'])
            v_score = float(np.mean(v_losses))
            if v_score < best_v:
                best_v = v_score; best_r_state = copy.deepcopy(recv.state_dict())
        recv.load_state_dict(best_r_state); recv.eval()
        for p in recv.parameters(): p.requires_grad_(False)

        # 2) Global DPS Teacher (15 epochs)
        set_seed(22 + test_sc)
        g = GlobalScorer(RESNET).to(DEVICE)
        opt = torch.optim.AdamW(g.parameters(), lr=1e-4, weight_decay=0.1)
        best_g = float('inf'); best_g_state = None
        for ep in range(1, 16):
            g.train(); rng = np.random.default_rng(2000 * test_sc + ep)
            order = rng.permutation(len(tr_im))
            sigma = 0.05 - 0.045 * (ep - 1) / 14.0
            for j in range(0, len(order), 16):
                ix = order[j:j + 16]
                x = torch.from_numpy(d4_aug(tr_im[ix], rng).transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
                opt.zero_grad(set_to_none=True)
                s = normalized_scores(score_image(g, 'global', x, a), a)
                mask = PerturbedMask.apply(s, a, torch.full((len(ix),), 25, device=DEVICE, dtype=torch.long), sigma, 300)
                loss = F.cross_entropy(logits(recv, apply_mask(x, mask)), torch.from_numpy(tr_y[ix]).to(DEVICE), weight=cw)
                loss.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 0.1); opt.step()
            vs = score_all(g, 'global', va_im)
            vbce = binary_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10)))['balanced_ce']
            if vbce < best_g:
                best_g = vbce; best_g_state = copy.deepcopy(g.state_dict())
        g.load_state_dict(best_g_state); g.eval()
        tr_gs = score_all(g, 'global', tr_im)
        q_tgt = rank_distribution(tr_gs, np.ones(tr_gs.shape, dtype=bool))
        del g; torch.cuda.empty_cache()

        # 3) Exact 5,096 B StagedBNN (20 float + 20 binary epochs)
        set_seed(22 + test_sc)
        bnn = StagedBNN().to(DEVICE)
        best_b = float('inf'); best_b_state = None
        for ep in range(1, 41):
            if ep in (1, 21):
                opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
            bnn.binary_weights = ep > 20; bnn.train()
            order = np.random.default_rng(3000 * test_sc + ep).permutation(len(tr_im))
            for j in range(0, len(order), 16):
                ix = order[j:j + 16]
                x = torch.from_numpy(tr_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
                opt.zero_grad(set_to_none=True)
                loss = distill_loss(score_image(bnn, 'local-bnn', x, a), a, torch.from_numpy(q_tgt[ix]).to(DEVICE))
                loss.backward(); opt.step()
                with torch.no_grad():
                    bnn.conv1.weight.clamp_(-1, 1); bnn.conv2.weight.clamp_(-1, 1)
            if ep > 20:
                vs = score_all(bnn, 'local-bnn', va_im)
                vbce = binary_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10)))['balanced_ce']
                if vbce < best_b:
                    best_b = vbce; best_b_state = copy.deepcopy(bnn.state_dict())
        bnn.load_state_dict(best_b_state); bnn.binary_weights = True; bnn.eval()

        # Fit training-only CDF -> integer scores on held-out test scene
        tr_raw = score_all(bnn, 'local-bnn', tr_im)
        cdf = np.sort(tr_raw.ravel())
        te_raw = score_all(bnn, 'local-bnn', te_im)
        te_u16 = np.clip(1000 * np.searchsorted(cdf, te_raw, side='right') // len(cdf), 0, 1000).astype(np.uint16)

        # Offline evaluation (5%, 10%, 20%, 40%, 100%) on FULL test scene AND non-overlapping stride-2 subset
        for keep in (0.05, 0.10, 0.20, 0.40, 1.00):
            if keep == 1.00:
                p_full = infer_probs(recv, te_im)
                offline_rows.append(dict(test_scene=test_sc, keep=keep, method='Full', **binary_metrics(te_y, p_full)))
                if te_y[te_no_mask].sum() > 0 and (te_y[te_no_mask] == 0).sum() > 0:
                    nonoverlap_rows.append(dict(test_scene=test_sc, keep=keep, method='Full',
                                                n_patches=int(te_no_mask.sum()), **binary_metrics(te_y[te_no_mask], p_full[te_no_mask])))
                continue
            bm = top_mask(te_u16.astype(np.float32), keep)
            rng = np.random.default_rng(10001 + test_sc * 100 + int(keep * 100))
            rm = np.zeros_like(bm)
            k = int(np.ceil(256 * keep))
            for i in range(len(te_im)):
                rm[i, rng.permutation(256)[:k]] = True
            for mname, marr in (('MaskedRecv+BNN', bm), ('MaskedRecv+Random', rm)):
                probs = infer_probs(recv, te_im, marr)
                offline_rows.append(dict(test_scene=test_sc, keep=keep, method=mname, **binary_metrics(te_y, probs)))
                if te_y[te_no_mask].sum() > 0 and (te_y[te_no_mask] == 0).sum() > 0:
                    nonoverlap_rows.append(dict(test_scene=test_sc, keep=keep, method=mname,
                                                n_patches=int(te_no_mask.sum()), **binary_metrics(te_y[te_no_mask], probs[te_no_mask])))

        # Network replay (1 s queue & 128 KiB queue, 3 seeds)
        for qbytes in (0, 131072):
            for pol in ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                accs, baccs, recs, fprs, f1s, bces, exqs, dels = [], [], [], [], [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on, summ = sim.run(te_u16, pol, sd, (11, 22, 33)[b], queue_bytes=qbytes)
                    mm = binary_metrics(te_y, infer_probs(recv, te_im, on))
                    accs.append(mm['accuracy']); baccs.append(mm['balanced_accuracy'])
                    recs.append(mm['fire_recall']); fprs.append(mm['false_positive_rate'])
                    f1s.append(mm['f1']); bces.append(mm['balanced_ce'])
                    exqs.append(summ['excess_queue']); dels.append(summ['delivery_pct'])
                net_rows.append(dict(
                    test_scene=test_sc, queue_bytes=qbytes, policy=pol,
                    accuracy=float(np.mean(accs)), balanced_accuracy=float(np.mean(baccs)),
                    fire_recall=float(np.mean(recs)), false_positive_rate=float(np.mean(fprs)),
                    f1=float(np.mean(f1s)), balanced_ce=float(np.mean(bces)),
                    excess_queue=float(np.mean(exqs)), J=float(np.mean(bces) + np.mean(exqs)),
                    delivery_pct=float(np.mean(dels)),
                ))
        m10 = [r for r in offline_rows if r['test_scene'] == test_sc and r['keep'] == 0.10]
        print(f'  [C1] Scene {test_sc} done in {time.monotonic()-t0:.1f}s | 10% BNN: acc={m10[0]["accuracy"]*100:.2f}% rec={m10[0]["fire_recall"]*100:.2f}% fpr={m10[0]["false_positive_rate"]*100:.2f}% f1={m10[0]["f1"]*100:.2f}% vs Rnd: acc={m10[1]["accuracy"]*100:.2f}% rec={m10[1]["fire_recall"]*100:.2f}% fpr={m10[1]["false_positive_rate"]*100:.2f}% f1={m10[1]["f1"]*100:.2f}%', flush=True)
        del recv, bnn; torch.cuda.empty_cache()

    save_csv(OUT / 'C1_sen2fire_loso_offline.csv', offline_rows)
    save_csv(OUT / 'C1_sen2fire_loso_nonoverlap.csv', nonoverlap_rows)
    save_csv(OUT / 'C1_sen2fire_loso_network.csv', net_rows)
    save_json(OUT / 'C1_sen2fire_loso.json', dict(offline=offline_rows, nonoverlap=nonoverlap_rows, network=net_rows))


def load_eurosat_split(path, max_n=None, seed=42):
    tbl = pq.read_table(path)
    img_col = tbl['image'].to_pylist()
    lbl_col = tbl['label'].to_numpy()
    idx = np.arange(len(lbl_col))
    if max_n is not None and max_n < len(idx):
        # Stratified deterministic sample across all 10 classes
        rng = np.random.default_rng(seed)
        chosen = []
        per_cls = max_n // 10
        for c in range(10):
            ci = idx[lbl_col == c]
            chosen.append(rng.choice(ci, size=min(per_cls, len(ci)), replace=False))
        idx = np.sort(np.concatenate(chosen))
    imgs = np.empty((len(idx), 256, 256, 3), dtype=np.uint8)
    for k, i in enumerate(idx):
        with Image.open(io.BytesIO(img_col[i]['bytes'])) as pil:
            imgs[k] = np.asarray(pil.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    return imgs, lbl_col[idx].astype(np.int64)


def run_exp_c2_eurosat(sim):
    print('[C2] Starting Second Task: EuroSAT Sentinel-2 10-Class Land-Cover Classification (R3 #7)...', flush=True)
    t0 = time.monotonic()
    # Load stratified train (6000), val (1500), test (2000 for offline, 750 for paired network replay)
    tr_im, tr_y = load_eurosat_split(EUROSAT_DIR / 'train.parquet', max_n=6000, seed=101)
    va_im, va_y = load_eurosat_split(EUROSAT_DIR / 'validation.parquet', max_n=1500, seed=102)
    te_im, te_y = load_eurosat_split(EUROSAT_DIR / 'test.parquet', max_n=2000, seed=103)
    print(f'  [C2] Loaded EuroSAT 10-class: train={len(tr_im)}, val={len(va_im)}, test={len(te_im)} in {time.monotonic()-t0:.1f}s', flush=True)

    # 1) Mask-aware 10-class YOLO11n-cls receiver (15 epochs)
    set_seed(22)
    recv = make_yolo_classifier(10, YOLO_PRE)
    opt = torch.optim.AdamW(recv.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 15)
    scaler = torch.amp.GradScaler('cuda')
    vrng = np.random.default_rng(9102)
    va_m10 = np.stack([np.isin(np.arange(256), vrng.permutation(256)[:26]) for _ in range(len(va_im))])
    best_v = float('inf'); best_r = None
    for ep in range(1, 16):
        recv.train(); rng = np.random.default_rng(5000 + ep)
        order = rng.permutation(len(tr_im))
        for j in range(0, len(order), 64):
            ix = order[j:j + 64]
            bim = d4_aug(tr_im[ix], rng)
            mb = np.ones((len(ix), 256), dtype=bool)
            for b_i in range(len(ix)):
                if rng.random() < 0.50:
                    r = rng.choice([0.05, 0.10, 0.20, 0.40, 0.60, 0.80])
                    mb[b_i] = False; mb[b_i, rng.permutation(256)[:int(np.ceil(256 * r))]] = True
            bim = black_fill(bim, mb)
            x = torch.from_numpy(bim.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.cross_entropy(logits(recv, x), torch.from_numpy(tr_y[ix]).to(DEVICE), label_smoothing=0.05)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        vc = multiclass_metrics(va_y, infer_probs(recv, va_im, None, 10))['ce']
        vm = multiclass_metrics(va_y, infer_probs(recv, va_im, va_m10, 10))['ce']
        if 0.5 * (vc + vm) < best_v:
            best_v = 0.5 * (vc + vm); best_r = copy.deepcopy(recv.state_dict())
    recv.load_state_dict(best_r); recv.eval()
    for p in recv.parameters(): p.requires_grad_(False)
    full_te = multiclass_metrics(te_y, infer_probs(recv, te_im, None, 10))
    print(f'  [C2] 10-class receiver full-image test: acc={full_te["accuracy"]*100:.2f}% macro_f1={full_te["macro_f1"]*100:.2f}% ce={full_te["ce"]:.4f}', flush=True)

    # 2) Global DPS Teacher (10 epochs on 3000 stratified train subset for speed & sharpness)
    dps_n = 3000
    dps_im, dps_y = tr_im[:dps_n], tr_y[:dps_n]
    set_seed(22)
    g = GlobalScorer(RESNET).to(DEVICE)
    opt = torch.optim.AdamW(g.parameters(), lr=1e-4, weight_decay=0.1)
    best_g = float('inf'); best_g_state = None
    for ep in range(1, 11):
        g.train(); rng = np.random.default_rng(6000 + ep)
        order = rng.permutation(dps_n)
        sigma = 0.05 - 0.045 * (ep - 1) / 9.0
        for j in range(0, dps_n, 16):
            ix = order[j:j + 16]
            x = torch.from_numpy(d4_aug(dps_im[ix], rng).transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
            a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
            opt.zero_grad(set_to_none=True)
            s = normalized_scores(score_image(g, 'global', x, a), a)
            mask = PerturbedMask.apply(s, a, torch.full((len(ix),), 25, device=DEVICE, dtype=torch.long), sigma, 250)
            loss = F.cross_entropy(logits(recv, apply_mask(x, mask)), torch.from_numpy(dps_y[ix]).to(DEVICE))
            loss.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 0.1); opt.step()
        vs = score_all(g, 'global', va_im)
        vce = multiclass_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10), 10))['ce']
        if vce < best_g:
            best_g = vce; best_g_state = copy.deepcopy(g.state_dict())
    g.load_state_dict(best_g_state); g.eval()
    tr_gs = score_all(g, 'global', tr_im)
    q_tgt = rank_distribution(tr_gs, np.ones(tr_gs.shape, dtype=bool))
    te_gs = score_all(g, 'global', te_im)
    del g; torch.cuda.empty_cache()

    # 3) Unmodified 3,697-param / 5,096 B StagedBNN (15 float + 15 binary epochs)
    set_seed(22)
    bnn = StagedBNN().to(DEVICE)
    assert sum(p.numel() for p in bnn.parameters()) == 3697
    best_b = float('inf'); best_b_state = None
    for ep in range(1, 31):
        if ep in (1, 16):
            opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
        bnn.binary_weights = ep > 15; bnn.train()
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
        if ep > 15:
            vs = score_all(bnn, 'local-bnn', va_im)
            vce = multiclass_metrics(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10), 10))['ce']
            if vce < best_b:
                best_b = vce; best_b_state = copy.deepcopy(bnn.state_dict())
    bnn.load_state_dict(best_b_state); bnn.binary_weights = True; bnn.eval()

    # Fit training-only CDF -> integer scores
    tr_raw = score_all(bnn, 'local-bnn', tr_im)
    cdf = np.sort(tr_raw.ravel())
    te_raw = score_all(bnn, 'local-bnn', te_im)
    te_u16 = np.clip(1000 * np.searchsorted(cdf, te_raw, side='right') // len(cdf), 0, 1000).astype(np.uint16)

    # Offline comparison across 5%, 10%, 20%, 40%, 100%
    off_rows = []
    for keep in (0.05, 0.10, 0.20, 0.40, 1.00):
        if keep == 1.00:
            off_rows.append(dict(keep=keep, method='Full', **full_te))
            continue
        bm = top_mask(te_u16.astype(np.float32), keep)
        gm = top_mask(te_gs, keep)
        rng = np.random.default_rng(10001 + int(keep * 100))
        rm = np.zeros_like(bm)
        k = int(np.ceil(256 * keep))
        for i in range(len(te_im)):
            rm[i, rng.permutation(256)[:k]] = True
        for name, marr in (('BNN', bm), ('Global-DPS', gm), ('Random', rm)):
            mm = multiclass_metrics(te_y, infer_probs(recv, te_im, marr, 10))
            off_rows.append(dict(keep=keep, method=name, **mm))
            print(f'  [C2] EuroSAT keep={int(keep*100):2d}% {name:10s}: acc={mm["accuracy"]*100:.2f}% f1={mm["macro_f1"]*100:.2f}% ce={mm["ce"]:.4f}', flush=True)

    # Paired C network replay on stratified 750 test images across all 8 backends
    net_idx = np.concatenate([np.flatnonzero(te_y == c)[:75] for c in range(10)])
    net_im, net_y, net_sc = te_im[net_idx], te_y[net_idx], te_u16[net_idx]
    net_rows = []
    for qbytes in (65536, 131072, 0):
        for pol in ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'aifo', 'packs', 'pushout', 'adaptive_pushout'):
            accs, f1s, ces, exqs, dels, p95s = [], [], [], [], [], []
            for b, sd in enumerate((10001, 10002, 10003)):
                on, summ = sim.run(net_sc, pol, sd, (11, 22, 33)[b], queue_bytes=qbytes)
                mm = multiclass_metrics(net_y, infer_probs(recv, net_im, on, 10))
                accs.append(mm['accuracy']); f1s.append(mm['macro_f1']); ces.append(mm['ce'])
                exqs.append(summ['excess_queue']); dels.append(summ['delivery_pct']); p95s.append(summ['e2e_delay_p95_ms'])
            net_rows.append(dict(
                queue_bytes=qbytes, policy=pol,
                accuracy=float(np.mean(accs)), macro_f1=float(np.mean(f1s)),
                ce=float(np.mean(ces)), excess_queue=float(np.mean(exqs)),
                J=float(np.mean(ces) + np.mean(exqs)),
                delivery_pct=float(np.mean(dels)), e2e_delay_p95_ms=float(np.mean(p95s)),
            ))
    save_csv(OUT / 'C2_eurosat_offline.csv', off_rows)
    save_csv(OUT / 'C2_eurosat_network.csv', net_rows)
    save_json(OUT / 'C2_eurosat.json', dict(full_test=full_te, offline=off_rows, network=net_rows))
    print(f'[C2] EuroSAT finished in {time.monotonic()-t0:.1f}s', flush=True)


def main():
    t0 = time.monotonic()
    sim = ReplayR3()
    run_exp_c1_sen2fire_loso(sim)
    run_exp_c2_eurosat(sim)
    print(f'[GPU1 ALL DONE] Total elapsed: {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
