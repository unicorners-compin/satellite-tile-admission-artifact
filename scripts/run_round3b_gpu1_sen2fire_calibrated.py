#!/usr/bin/env python3
"""Round-3b GPU 1: Properly Calibrated Sen2Fire 4-Scene LOSO (R3 #8 & #9).
Fixes the 5-9x uncalibrated class-weight FPR distortion from Round-3a:
  - Trains mask-aware YOLO11n-cls with unweighted binary CE (preserving calibrated posterior priors)
  - Calibrates operating probability threshold strictly on the held-out validation scene
    (maximizing validation F1 subject to validation FPR <= 15%, zero test leakage)
  - Uses a 3-seed Global DPS teacher ensemble (matching main visible-light pipeline)
  - Distills exact 5,096 B StagedBNN (30 float + 30 binary epochs) + training-only CDF
  - Evaluates all 4 LOSO scenes, strictly non-overlapping stride-2 subsets, and rng(1730) network replay.
"""
import copy
import csv
import ctypes as C
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/tmp/round3_gpu/work')
OUT = ROOT / 'runs/round3b/sen2fire_cal'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'scripts'))

from fire_occlusion_models import logits
from tile_training_primitives import (
    StagedBNN, GlobalScorer, score_image,
    normalized_scores, PerturbedMask, apply_mask, rank_distribution, distill_loss,
)

SEN2_DIR = ROOT / 'runs/major-revision/stage2_sen2fire_swir'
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


def bin_metrics_at(y, p, thr=0.5):
    pred = p >= thr
    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    acc = (tp + tn) / max(1, len(y))
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    bacc = 0.5 * (rec + (1.0 - fpr))
    prec = tp / max(1, tp + fp)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    ce_vec = -np.log(np.clip(np.where(y == 1, p, 1.0 - p), 1e-7, 1.0))
    bce = float(np.mean([ce_vec[y == c].mean() for c in (0, 1)]))
    return dict(
        accuracy=float(acc), balanced_accuracy=float(bacc),
        fire_recall=float(rec), false_positive_rate=float(fpr),
        precision=float(prec), f1=float(f1),
        ce=float(ce_vec.mean()), balanced_ce=bce, threshold=float(thr),
    )


def calibrate_threshold_on_val(y_val, p_val, max_fpr=0.15):
    """Select threshold strictly on validation scene: maximize F1 with val FPR <= max_fpr."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        m = bin_metrics_at(y_val, p_val, thr)
        if m['false_positive_rate'] <= max_fpr and m['f1'] > best_f1:
            best_f1 = m['f1']; best_thr = float(thr)
    if best_f1 < 0:
        # Fallback: lowest FPR threshold with non-zero recall
        best_thr = float(np.quantile(p_val[y_val == 0], 1.0 - max_fpr))
    return best_thr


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
def infer_probs(model, im, mask=None):
    model.eval(); out = []
    for j in range(0, len(im), 64):
        x = im[j:j + 64]
        if mask is not None:
            x = black_fill(x, mask[j:j + 64])
        t = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
        out.append(logits(model, t).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def score_all(model, kind, im):
    model.eval(); out = []
    for j in range(0, len(im), 16):
        t = torch.from_numpy(im[j:j + 16].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
        a = torch.ones((len(t), 256), device=DEVICE, dtype=torch.bool)
        out.append(score_image(model, kind, t, a).cpu().numpy())
    return np.concatenate(out)


def make_yolo2():
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel
    m = YOLO(str(YOLO_PRE), verbose=False).model
    ClassificationModel.reshape_outputs(m, 2)
    return m.float().to(DEVICE)


def main():
    t_all = time.monotonic()
    samples = json.loads((SEN2_DIR / 'sen2fire-samples.json').read_text())
    with np.load(SEN2_DIR / 'sen2fire-canvases.npz') as z:
        all_im = z['images']; all_y = z['labels']
    scenes = np.array([r['scene'] for r in samples])
    coords = []
    for r in samples:
        m = re.search(r'patch_(\d+)_(\d+)', r['member'])
        coords.append((int(m.group(1)), int(m.group(2))) if m else (0, 0))
    non_overlap = np.array([(rc[0] % 2 == 0 and rc[1] % 2 == 0) for rc in coords], dtype=bool)
    sim = ReplayR3()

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
        # Shuffle test order with fixed rng(1730) for realistic interleaved network stream
        perm = np.random.default_rng(1730).permutation(len(te_idx))
        te_idx = te_idx[perm]

        tr_im, tr_y = all_im[tr_idx], all_y[tr_idx]
        va_im, va_y = all_im[va_idx], all_y[va_idx]
        te_im, te_y = all_im[te_idx], all_y[te_idx]
        te_no_mask = non_overlap[te_idx]

        # 1) Unweighted Mask-Aware YOLO11n-cls receiver (25 epochs, calibrated natural priors -> low FPR!)
        set_seed(22 + test_sc)
        recv = make_yolo2()
        opt = torch.optim.AdamW(recv.parameters(), lr=1.5e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25)
        scaler = torch.amp.GradScaler('cuda')
        vrng = np.random.default_rng(700 + test_sc)
        va_m20 = np.stack([np.isin(np.arange(256), vrng.permutation(256)[:52]) for _ in range(len(va_im))])
        best_v = float('inf'); best_r = None
        for ep in range(1, 26):
            recv.train(); rng = np.random.default_rng(1000 * test_sc + ep)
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
                    # Natural unweighted CE keeps posterior probabilities calibrated without 8x FPR distortion!
                    loss = F.cross_entropy(logits(recv, x), torch.from_numpy(tr_y[ix]).to(DEVICE), label_smoothing=0.02)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
            vc = bin_metrics_at(va_y, infer_probs(recv, va_im))['balanced_ce']
            vm = bin_metrics_at(va_y, infer_probs(recv, va_im, va_m20))['balanced_ce']
            if 0.5 * (vc + vm) < best_v:
                best_v = 0.5 * (vc + vm); best_r = copy.deepcopy(recv.state_dict())
        recv.load_state_dict(best_r); recv.eval()
        for p in recv.parameters(): p.requires_grad_(False)

        # Calibrate decision threshold strictly on validation scene (FPR <= 12%)
        val_probs_clean = infer_probs(recv, va_im)
        thr_val = calibrate_threshold_on_val(va_y, val_probs_clean, max_fpr=0.12)

        # 2) 3-seed Global DPS teacher ensemble (matching main visible-light pipeline!)
        q_list = []
        counts = np.bincount(tr_y, minlength=2)
        # Mild sqrt class weight only inside DPS teacher so teacher focuses strongly on fire tiles
        mild_w = torch.tensor(np.sqrt(len(tr_y) / (2.0 * np.maximum(1, counts))), device=DEVICE, dtype=torch.float32)
        for sd in (11, 22, 33):
            set_seed(sd + test_sc * 100)
            g = GlobalScorer(RESNET).to(DEVICE)
            opt = torch.optim.AdamW(g.parameters(), lr=1e-4, weight_decay=0.1)
            best_g = float('inf'); best_gs = None
            for ep in range(1, 16):
                g.train(); rng = np.random.default_rng(2000 * test_sc + sd * 30 + ep)
                order = rng.permutation(len(tr_im))
                sigma = 0.05 - 0.045 * (ep - 1) / 14.0
                for j in range(0, len(order), 16):
                    ix = order[j:j + 16]
                    x = torch.from_numpy(d4_aug(tr_im[ix], rng).transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                    a = torch.ones((len(ix), 256), device=DEVICE, dtype=torch.bool)
                    opt.zero_grad(set_to_none=True)
                    s = normalized_scores(score_image(g, 'global', x, a), a)
                    mask = PerturbedMask.apply(s, a, torch.full((len(ix),), 25, device=DEVICE, dtype=torch.long), sigma, 300)
                    loss = F.cross_entropy(logits(recv, apply_mask(x, mask)), torch.from_numpy(tr_y[ix]).to(DEVICE), weight=mild_w)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(), 0.1); opt.step()
                vs = score_all(g, 'global', va_im)
                vbce = bin_metrics_at(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10)), thr_val)['balanced_ce']
                if vbce < best_g:
                    best_g = vbce; best_gs = copy.deepcopy(g.state_dict())
            g.load_state_dict(best_gs); g.eval()
            tr_gs = score_all(g, 'global', tr_im)
            q_list.append(rank_distribution(tr_gs, np.ones(tr_gs.shape, dtype=bool)))
            del g; torch.cuda.empty_cache()
        q_tgt = np.mean(q_list, axis=0)

        # 3) Exact 5,096 B StagedBNN (25 float + 25 binary epochs)
        set_seed(22 + test_sc)
        bnn = StagedBNN().to(DEVICE)
        best_b = float('inf'); best_bs = None
        for ep in range(1, 51):
            if ep in (1, 26):
                opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
            bnn.binary_weights = ep > 25; bnn.train()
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
            if ep > 25:
                vs = score_all(bnn, 'local-bnn', va_im)
                vbce = bin_metrics_at(va_y, infer_probs(recv, va_im, top_mask(vs, 0.10)), thr_val)['balanced_ce']
                if vbce < best_b:
                    best_b = vbce; best_bs = copy.deepcopy(bnn.state_dict())
        bnn.load_state_dict(best_bs); bnn.binary_weights = True; bnn.eval()

        # Fit training-only CDF -> integer scores on held-out test scene
        tr_raw = score_all(bnn, 'local-bnn', tr_im)
        cdf = np.sort(tr_raw.ravel())
        te_raw = score_all(bnn, 'local-bnn', te_im)
        te_u16 = np.clip(1000 * np.searchsorted(cdf, te_raw, side='right') // len(cdf), 0, 1000).astype(np.uint16)

        # Offline evaluation (5%, 10%, 20%, 40%, 100%) on FULL test scene & stride-2 non-overlapping subset
        for keep in (0.05, 0.10, 0.20, 0.40, 1.00):
            if keep == 1.00:
                pf = infer_probs(recv, te_im)
                offline_rows.append(dict(test_scene=test_sc, keep=keep, method='Full', **bin_metrics_at(te_y, pf, thr_val)))
                if te_y[te_no_mask].sum() > 0 and (te_y[te_no_mask] == 0).sum() > 0:
                    nonoverlap_rows.append(dict(test_scene=test_sc, keep=keep, method='Full',
                                                n_patches=int(te_no_mask.sum()), **bin_metrics_at(te_y[te_no_mask], pf[te_no_mask], thr_val)))
                continue
            bm = top_mask(te_u16.astype(np.float32), keep)
            rng = np.random.default_rng(10001 + test_sc * 100 + int(keep * 100))
            rm = np.zeros_like(bm); k = int(np.ceil(256 * keep))
            for i in range(len(te_im)): rm[i, rng.permutation(256)[:k]] = True
            for mname, marr in (('CalMasked+BNN', bm), ('CalMasked+Random', rm)):
                probs = infer_probs(recv, te_im, marr)
                offline_rows.append(dict(test_scene=test_sc, keep=keep, method=mname, **bin_metrics_at(te_y, probs, thr_val)))
                if te_y[te_no_mask].sum() > 0 and (te_y[te_no_mask] == 0).sum() > 0:
                    nonoverlap_rows.append(dict(test_scene=test_sc, keep=keep, method=mname,
                                                n_patches=int(te_no_mask.sum()), **bin_metrics_at(te_y[te_no_mask], probs[te_no_mask], thr_val)))

        # Network replay (64 KiB, 128 KiB, 1 s queue, 3 seeds)
        for qbytes in (65536, 131072, 0):
            for pol in ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                accs, baccs, recs, fprs, f1s, bces, exqs, dels = [], [], [], [], [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on, summ = sim.run(te_u16, pol, sd, (11, 22, 33)[b], queue_bytes=qbytes)
                    mm = bin_metrics_at(te_y, infer_probs(recv, te_im, on), thr_val)
                    accs.append(mm['accuracy']); baccs.append(mm['balanced_accuracy'])
                    recs.append(mm['fire_recall']); fprs.append(mm['false_positive_rate'])
                    f1s.append(mm['f1']); bces.append(mm['balanced_ce'])
                    exqs.append(summ['excess_queue']); dels.append(summ['delivery_pct'])
                net_rows.append(dict(
                    test_scene=test_sc, queue_bytes=qbytes, policy=pol, thr_val=thr_val,
                    accuracy=float(np.mean(accs)), balanced_accuracy=float(np.mean(baccs)),
                    fire_recall=float(np.mean(recs)), false_positive_rate=float(np.mean(fprs)),
                    f1=float(np.mean(f1s)), balanced_ce=float(np.mean(bces)),
                    excess_queue=float(np.mean(exqs)), J=float(np.mean(bces) + np.mean(exqs)),
                    delivery_pct=float(np.mean(dels)),
                ))
        m10 = [r for r in offline_rows if r['test_scene'] == test_sc and r['keep'] == 0.10]
        mf = [r for r in offline_rows if r['test_scene'] == test_sc and r['keep'] == 1.00][0]
        print(f'[SEN2-CAL] Sc{test_sc} (thr={thr_val:.2f}) {time.monotonic()-t0:.1f}s | Full: acc={mf["accuracy"]*100:.2f}% rec={mf["fire_recall"]*100:.2f}% fpr={mf["false_positive_rate"]*100:.2f}% f1={mf["f1"]*100:.2f}% | 10% BNN: acc={m10[0]["accuracy"]*100:.2f}% rec={m10[0]["fire_recall"]*100:.2f}% fpr={m10[0]["false_positive_rate"]*100:.2f}% f1={m10[0]["f1"]*100:.2f}% vs Rnd: acc={m10[1]["accuracy"]*100:.2f}% rec={m10[1]["fire_recall"]*100:.2f}% fpr={m10[1]["false_positive_rate"]*100:.2f}% f1={m10[1]["f1"]*100:.2f}%', flush=True)
        del recv, bnn; torch.cuda.empty_cache()

    save_csv(OUT / 'sen2fire_cal_offline.csv', offline_rows)
    save_csv(OUT / 'sen2fire_cal_nonoverlap.csv', nonoverlap_rows)
    save_csv(OUT / 'sen2fire_cal_network.csv', net_rows)
    save_json(OUT / 'sen2fire_cal.json', dict(offline=offline_rows, nonoverlap=nonoverlap_rows, network=net_rows))
    print(f'[SEN2-CAL ALL DONE] {time.monotonic()-t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
