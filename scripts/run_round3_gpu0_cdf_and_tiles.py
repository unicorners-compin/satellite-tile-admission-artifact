#!/usr/bin/env python3
"""Round-3 GPU 0 Experiments (R3 #3 Frozen CDF Distribution Shift + R3 #4 Multi-Tile-Size 8x8/16x16/32x32)."""
import ast
import copy
import csv
import ctypes as C
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path('/tmp/round3_gpu/work')
OUT = ROOT / 'runs/round3/gpu0'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'scripts'))

from fire_occlusion_experiment import data, metrics
from fire_occlusion_models import teacher_model, logits, TileBNN
from tile_training_primitives import StagedBNN, PacketScorer, PerturbedMask, normalized_scores, rank_distribution, distill_loss

PILOT = ROOT / 'reference/results/issue-1/fire-occlusion-pilot-20261005-v1'
MODEL_BIN = ROOT / 'reference/results/issue-1/tile-node-native-bnn-20261006-v2/artifacts/fire-tile-bnn.bin'
CURVES = ROOT / 'reference/results/issue-1/tile-threshold-curve-20261008-v2/artifacts'
RESNET = ROOT / 'runs/major-revision/stage2_ml/upstream/resnet18-f37072fd.pth'
STAGE1 = ROOT / 'runs/major-revision/stage1_network'
DEVICE = 'cuda:0'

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


def load_native_bnn(bin_path):
    tree = ast.parse((ROOT / 'scripts/tile_bnn_native.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == 'NativeBNN']
    env = dict(globals(), C=C, LIB=ROOT / 'build/tile_bnn_native.so')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'native_bnn_ast', 'exec'), env)
    return env['NativeBNN'](bin_path)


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

        # Spread tile releases uniformly over the first 256 ms of each 1 s frame window.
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


@torch.inference_mode()
def eval_yolo_masks(model, images, masks, tile_size=16):
    g = 256 // tile_size
    out = []
    for j in range(0, len(images), 64):
        im = images[j:j + 64]
        if masks is not None:
            m = masks[j:j + 64].reshape(-1, g, g).repeat(tile_size, 1).repeat(tile_size, 2)[..., None]
            im = im * m
        x = torch.from_numpy(im.transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
        out.append(logits(model, x).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def apply_shift(images, name):
    f = images.astype(np.float32)
    rng = np.random.default_rng(20261224)
    if name == 'clean':
        return images.copy()
    if name == 'bright_plus20':
        return np.clip(np.rint(f * 1.20), 0, 255).astype(np.uint8)
    if name == 'bright_minus20':
        return np.clip(np.rint(f * 0.80), 0, 255).astype(np.uint8)
    if name == 'haze_low_contrast':
        return np.clip(np.rint((f - 128.0) * 0.70 + 128.0 + 20.0), 0, 255).astype(np.uint8)
    if name == 'gauss_noise_15':
        return np.clip(np.rint(f + rng.normal(0.0, 15.0, f.shape)), 0, 255).astype(np.uint8)
    if name == 'warm_shift':
        s = np.array([1.12, 1.00, 0.88], dtype=np.float32)
        return np.clip(np.rint(f * s), 0, 255).astype(np.uint8)
    if name == 'cool_shift':
        s = np.array([0.88, 1.00, 1.12], dtype=np.float32)
        return np.clip(np.rint(f * s), 0, 255).astype(np.uint8)
    raise ValueError(name)


def sliding_window_cdf_scores(raw_scores, win=1024):
    """Causal online sliding-window empirical quantile recalibration (zero labels, 4 KB state)."""
    flat = raw_scores.ravel()
    out = np.empty(len(flat), dtype=np.uint16)
    buf = np.empty(win, dtype=np.float32)
    used = 0
    pos = 0
    for i, val in enumerate(flat):
        if used < win:
            buf[used] = val; used += 1
            rank = int(np.sum(buf[:used] <= val))
            out[i] = min(1000, int(1000 * rank // used))
        else:
            buf[pos] = val; pos = (pos + 1) % win
            rank = int(np.sum(buf <= val))
            out[i] = min(1000, int(1000 * rank // win))
    return out.reshape(raw_scores.shape)


def run_exp_b1_cdf_shift(images, active, y, test_ids, receiver, sim):
    print('[B1] Starting Frozen CDF Distribution Shift Study (R3 #3)...', flush=True)
    native = load_native_bnn(MODEL_BIN)
    test_im = images[test_ids]
    test_act = active[test_ids]
    test_y = y[test_ids]
    shifts = ['clean', 'bright_plus20', 'bright_minus20', 'haze_low_contrast',
              'gauss_noise_15', 'warm_shift', 'cool_shift']
    drift_rows = []
    net_rows = []

    for sh in shifts:
        t0 = time.monotonic()
        sim_im = apply_shift(test_im, sh)
        # Keep letterbox inactive border pixels zeroed exactly as in real pipeline.
        act_px = test_act.reshape(-1, 16, 16).repeat(16, 1).repeat(16, 2)[..., None]
        sim_im = sim_im * act_px

        raw_sc = np.empty((len(test_ids), 256), dtype=np.float32)
        frozen_sc = np.empty((len(test_ids), 256), dtype=np.uint16)
        tiles = sim_im.reshape(len(test_ids), 16, 16, 16, 16, 3).transpose(0, 1, 3, 2, 4, 5).reshape(len(test_ids), 256, 16, 16, 3)
        for i in range(len(test_ids)):
            for j in range(256):
                r, s = native.infer(np.ascontiguousarray(tiles[i, j]))
                raw_sc[i, j] = r; frozen_sc[i, j] = s

        online_sc = sliding_window_cdf_scores(raw_sc, win=1024)

        # Evaluate full-image, offline 10% (Frozen BNN vs Random)
        full_m = binary_metrics(test_y, eval_yolo_masks(receiver, sim_im, None))
        bnn_mask = np.zeros_like(test_act, dtype=bool)
        rnd_mask = np.zeros_like(test_act, dtype=bool)
        rng = np.random.default_rng(10001)
        for i in range(len(test_ids)):
            cands = np.flatnonzero(test_act[i])
            k = max(1, int(np.floor(0.10 * len(cands))))
            bnn_mask[i, cands[np.argsort(-frozen_sc[i, cands].astype(np.int32), kind='stable')[:k]]] = True
            rnd_mask[i, rng.permutation(cands)[:k]] = True
        off_bnn = binary_metrics(test_y, eval_yolo_masks(receiver, sim_im, bnn_mask))
        off_rnd = binary_metrics(test_y, eval_yolo_masks(receiver, sim_im, rnd_mask))

        # Quantile / admission-rate drift over active tiles
        act_frozen = frozen_sc[test_act]
        act_online = online_sc[test_act]
        admit_f = {tau: float((act_frozen >= tau).mean()) for tau in (500, 750, 850, 900)}
        admit_o = {tau: float((act_online >= tau).mean()) for tau in (500, 750, 850, 900)}
        mean_abs_drift_f = float(np.mean([abs(admit_f[t] - (1.0 - t / 1000.0)) for t in (500, 750, 850, 900)]))
        mean_abs_drift_o = float(np.mean([abs(admit_o[t] - (1.0 - t / 1000.0)) for t in (500, 750, 850, 900)]))

        drow = dict(
            shift=sh,
            full_acc=full_m['accuracy'], full_recall=full_m['fire_recall'], full_bce=full_m['balanced_ce'],
            off10_bnn_acc=off_bnn['accuracy'], off10_bnn_recall=off_bnn['fire_recall'], off10_bnn_bce=off_bnn['balanced_ce'],
            off10_rnd_acc=off_rnd['accuracy'], off10_rnd_recall=off_rnd['fire_recall'], off10_rnd_bce=off_rnd['balanced_ce'],
            frozen_admit_500=admit_f[500], frozen_admit_750=admit_f[750], frozen_admit_850=admit_f[850], frozen_admit_900=admit_f[900],
            frozen_mean_abs_drift=mean_abs_drift_f,
            online_admit_500=admit_o[500], online_admit_750=admit_o[750], online_admit_850=admit_o[850], online_admit_900=admit_o[900],
            online_mean_abs_drift=mean_abs_drift_o,
        )
        drift_rows.append(drow)

        # Network replay (1 s queue, 3 seeds) for Frozen CDF vs Online Sliding-Window CDF
        for cal_mode, sc_mat in (('frozen_cdf', frozen_sc), ('online_window_cdf', online_sc)):
            for pol in ('ordinary', 'fixed', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                if cal_mode == 'online_window_cdf' and pol in ('ordinary', 'pushout'):
                    continue
                accs, recs, bces, exqs, dels = [], [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on, summ = sim.run(sc_mat, 16000, pol, sd, (11, 22, 33)[b], queue_bytes=0)
                    nm = binary_metrics(test_y, eval_yolo_masks(receiver, sim_im, on))
                    accs.append(nm['accuracy']); recs.append(nm['fire_recall']); bces.append(nm['balanced_ce'])
                    exqs.append(summ['excess_queue']); dels.append(summ['delivery_pct'])
                net_rows.append(dict(
                    shift=sh, calibration=cal_mode, policy=pol,
                    accuracy=float(np.mean(accs)), fire_recall=float(np.mean(recs)),
                    balanced_ce=float(np.mean(bces)), excess_queue=float(np.mean(exqs)),
                    J=float(np.mean(bces) + np.mean(exqs)), delivery_pct=float(np.mean(dels)),
                ))
        print(f'  [B1] {sh:18s} done in {time.monotonic()-t0:.1f}s | frozen_drift={mean_abs_drift_f:.3f} online_drift={mean_abs_drift_o:.3f} | off10 BNN={off_bnn["accuracy"]*100:.2f}% vs Rnd={off_rnd["accuracy"]*100:.2f}%', flush=True)

    native.close()
    save_csv(OUT / 'B1_cdf_shift_offline.csv', drift_rows)
    save_csv(OUT / 'B1_cdf_shift_network.csv', net_rows)
    save_json(OUT / 'B1_cdf_shift.json', dict(offline=drift_rows, network=net_rows))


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
        # ResNet18 up to layer2 has stride 8: input (grid_size*8) -> (grid_size, grid_size)
        in_sz = self.grid_size * 8
        low = F.interpolate(x, size=(in_sz, in_sz), mode='bilinear', align_corners=False) if x.shape[-1] != in_sz else x
        return self.head(self.body((low - self.mean) / self.std)).flatten(1)


def active_grid_for_size(images, tile_size):
    """Exact letterbox active-tile mask for arbitrary tile size (8, 16, 32)."""
    g = 256 // tile_size
    blocks = images.reshape(len(images), g, tile_size, g, tile_size, 3)
    return (blocks.max(axis=(2, 4, 5)) > 0).reshape(len(images), g * g)


def score_bnn_multisize(model, x, active_b, tile_size):
    g = 256 // tile_size
    m_tiles = g * g
    tiles = x.reshape(-1, 3, g, tile_size, g, tile_size).permute(0, 2, 4, 1, 3, 5).reshape(-1, m_tiles, 3, tile_size, tile_size)
    # Process in chunks to keep GPU memory low for 8x8 (1024 tiles/img)
    sel = tiles[active_b]
    outs = []
    for j in range(0, len(sel), 4096):
        outs.append(model(sel[j:j + 4096]))
    s = torch.cat(outs, dim=0)
    out = torch.zeros(active_b.shape, device=x.device, dtype=s.dtype)
    return out.masked_scatter(active_b, s)


def apply_mask_multisize(x, mask, tile_size):
    g = 256 // tile_size
    return (x * mask.reshape(-1, 1, g, g).repeat_interleave(tile_size, 2).repeat_interleave(tile_size, 3)).contiguous()


def bench_bnn_cpu_latency(model, tile_size, n_tiles=2000):
    """Benchmark exact 3,697-param StagedBNN CPU forward latency for a given tile size."""
    m_cpu = copy.deepcopy(model).cpu().eval()
    m_cpu.binary_weights = True
    torch.set_num_threads(1)
    x = torch.rand(1, 3, tile_size, tile_size)
    with torch.inference_mode():
        for _ in range(100):
            _ = m_cpu(x)
        times = []
        for _ in range(n_tiles):
            t0 = time.perf_counter_ns()
            _ = m_cpu(x)
            times.append(time.perf_counter_ns() - t0)
    torch.set_num_threads(4)
    return float(np.median(times) / 1000.0), float(np.mean(times) / 1000.0)


def run_exp_b2_tile_sizes(images, y, splits, receiver, sim):
    print('[B2] Starting Multi-Tile-Size Comparison (8x8, 16x16, 32x32) (R3 #4)...', flush=True)
    train_ids = splits['train']; val_ids = splits['val']; test_ids = splits['test']
    train_im, train_y = images[train_ids], y[train_ids]
    val_im, val_y = images[val_ids], y[val_ids]
    test_im, test_y = images[test_ids], y[test_ids]

    offline_rows = []
    net_rows = []
    hw_rows = []

    # Wire geometry contract: 206 B fixed protocol header, 1500 B Ethernet MTU.
    # 8x8: 192 B payload + 206 B = 398 B (1 frame/tile, 1024 frames/img)
    # 16x16: 768 B payload + 206 B = 974 B (1 frame/tile, 256 frames/img)
    # 32x32: 3072 B payload > 1500 B MTU -> 3 fragments x (1024 B + 206 B = 1230 B) = 3690 B/tile (192 frames/img)
    geom_cfg = {
        8: dict(frags=1, payload_b=192, frame_b=398, frames_per_img=1024, header_overhead_pct=206.0 / 398.0 * 100.0),
        16: dict(frags=1, payload_b=768, frame_b=974, frames_per_img=256, header_overhead_pct=206.0 / 974.0 * 100.0),
        32: dict(frags=3, payload_b=3072, frame_b=1230, frames_per_img=192, header_overhead_pct=(3 * 206.0) / (3 * 1230.0) * 100.0),
    }

    for ts in (8, 16, 32):
        t0 = time.monotonic()
        g = 256 // ts
        m_tiles = g * g
        cfg = geom_cfg[ts]
        print(f'  [B2] === Tile size {ts}x{ts} ({m_tiles} tiles/img, {cfg["frames_per_img"]} frames/img @ {cfg["frame_b"]} B) ===', flush=True)

        act_tr = active_grid_for_size(train_im, ts)
        act_va = active_grid_for_size(val_im, ts)
        act_te = active_grid_for_size(test_im, ts)

        # 1) Train Global DPS Teacher (20 epochs, seed 22)
        set_seed(22)
        teacher = MultiSizeGlobalScorer(RESNET, g).to(DEVICE)
        opt = torch.optim.AdamW(teacher.parameters(), lr=1e-4, weight_decay=0.1)
        best_val = float('inf'); best_t_state = None
        for ep in range(1, 21):
            teacher.train()
            rng = np.random.default_rng(2200 + ep)
            order = rng.permutation(len(train_im))
            sigma = 0.05 - 0.045 * (ep - 1) / 19.0
            n_pert = 200 if ts == 8 else 400
            bs = 8 if ts == 8 else 16
            for j in range(0, len(order), bs):
                ix = order[j:j + bs]
                x = torch.from_numpy(train_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.from_numpy(act_tr[ix]).to(DEVICE)
                flips = rng.random(len(ix)) < 0.5
                if flips.any():
                    fl_t = torch.from_numpy(flips).to(DEVICE)
                    x[fl_t] = x[fl_t].flip(-1)
                    a_2d = a.reshape(-1, g, g)
                    a_2d[fl_t] = a_2d[fl_t].flip(-1)
                    a = a_2d.reshape(-1, m_tiles)
                opt.zero_grad(set_to_none=True)
                s = normalized_scores(teacher(x), a)
                k = torch.clamp((a.sum(1) * 0.10).floor().long(), min=1)
                mask = PerturbedMask.apply(s, a, k, sigma, n_pert)
                loss = F.cross_entropy(logits(receiver, apply_mask_multisize(x, mask, ts)),
                                       torch.from_numpy(train_y[ix]).to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 0.1)
                opt.step()
            # Validation at 10%
            teacher.eval()
            with torch.inference_mode():
                vs = []
                for j in range(0, len(val_im), 32):
                    vx = torch.from_numpy(val_im[j:j + 32].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                    vs.append(teacher(vx).cpu().numpy())
                vs = np.concatenate(vs)
            vm = np.zeros_like(act_va, dtype=bool)
            for i in range(len(val_im)):
                c = np.flatnonzero(act_va[i])
                vm[i, c[np.argsort(-vs[i, c], kind='stable')[:max(1, int(np.floor(0.10 * len(c))))]]] = True
            vbce = binary_metrics(val_y, eval_yolo_masks(receiver, val_im, vm, ts))['balanced_ce']
            if vbce < best_val:
                best_val = vbce; best_t_state = copy.deepcopy(teacher.state_dict())
        teacher.load_state_dict(best_t_state); teacher.eval()

        # Compute teacher rank targets on train
        with torch.inference_mode():
            tr_ts = []
            for j in range(0, len(train_im), 32):
                tx = torch.from_numpy(train_im[j:j + 32].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                tr_ts.append(teacher(tx).cpu().numpy())
            tr_ts = np.concatenate(tr_ts)
        q_targets = rank_distribution(tr_ts, act_tr)
        del teacher; torch.cuda.empty_cache()

        # 2) Train exact 3,697-param StagedBNN (20 float + 20 binary epochs)
        set_seed(22)
        bnn = StagedBNN().to(DEVICE)
        assert sum(p.numel() for p in bnn.parameters()) == 3697
        best_b_val = float('inf'); best_b_state = None
        for ep in range(1, 41):
            if ep in (1, 21):
                opt = torch.optim.Adam(bnn.parameters(), lr=0.001 if ep == 1 else 0.0001)
            bnn.binary_weights = ep > 20
            bnn.train()
            order = np.random.default_rng(22000 + ep).permutation(len(train_im))
            bs = 8 if ts == 8 else 16
            for j in range(0, len(order), bs):
                ix = order[j:j + bs]
                x = torch.from_numpy(train_im[ix].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                a = torch.from_numpy(act_tr[ix]).to(DEVICE)
                tgt = torch.from_numpy(q_targets[ix]).to(DEVICE)
                opt.zero_grad(set_to_none=True)
                sc = score_bnn_multisize(bnn, x, a, ts)
                loss = distill_loss(sc, a, tgt)
                loss.backward(); opt.step()
                with torch.no_grad():
                    bnn.conv1.weight.clamp_(-1, 1); bnn.conv2.weight.clamp_(-1, 1)
            if ep > 20:
                bnn.eval()
                with torch.inference_mode():
                    vs = []
                    for j in range(0, len(val_im), 16):
                        vx = torch.from_numpy(val_im[j:j + 16].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                        va = torch.from_numpy(act_va[j:j + 16]).to(DEVICE)
                        vs.append(score_bnn_multisize(bnn, vx, va, ts).cpu().numpy())
                    vs = np.concatenate(vs)
                vm = np.zeros_like(act_va, dtype=bool)
                for i in range(len(val_im)):
                    c = np.flatnonzero(act_va[i])
                    vm[i, c[np.argsort(-vs[i, c], kind='stable')[:max(1, int(np.floor(0.10 * len(c))))]]] = True
                vbce = binary_metrics(val_y, eval_yolo_masks(receiver, val_im, vm, ts))['balanced_ce']
                if vbce < best_b_val:
                    best_b_val = vbce; best_b_state = copy.deepcopy(bnn.state_dict())
        bnn.load_state_dict(best_b_state); bnn.binary_weights = True; bnn.eval()

        # Fit training-only empirical CDF and score test tiles
        with torch.inference_mode():
            tr_raw = []
            for j in range(0, len(train_im), 16):
                tx = torch.from_numpy(train_im[j:j + 16].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                ta = torch.from_numpy(act_tr[j:j + 16]).to(DEVICE)
                tr_raw.append(score_bnn_multisize(bnn, tx, ta, ts).cpu().numpy())
            tr_raw = np.concatenate(tr_raw)
            cdf = np.sort(tr_raw[act_tr])

            te_raw = []
            for j in range(0, len(test_im), 16):
                tx = torch.from_numpy(test_im[j:j + 16].transpose(0, 3, 1, 2).copy()).to(DEVICE).float() / 255.0
                ta = torch.from_numpy(act_te[j:j + 16]).to(DEVICE)
                te_raw.append(score_bnn_multisize(bnn, tx, ta, ts).cpu().numpy())
            te_raw = np.concatenate(te_raw)

        te_u16 = np.clip(1000 * np.searchsorted(cdf, te_raw, side='right') // len(cdf), 0, 1000).astype(np.uint16)
        te_u16[~act_te] = 0

        # Benchmark PyTorch CPU latency ratio (and scale relative to native C 16x16 = 4.69 us)
        med_us, mean_us = bench_bnn_cpu_latency(bnn, ts, n_tiles=1000)
        # FLOPs / MACs scale cleanly with pixel area (ts*ts): 8x8 = 0.25x, 16x16 = 1x, 32x32 = 4x per tile
        # Native C cost proxy scaled by exact conv area ratio (preserving exact 16x16 measured 16 us x86 replay proxy)
        native_tile_ns = int(round(16000 * (ts * ts) / (16 * 16)))
        hw_rows.append(dict(
            tile_size=ts, tiles_per_img=m_tiles, frames_per_img=cfg['frames_per_img'],
            frags_per_tile=cfg['frags'], payload_bytes=cfg['payload_b'], frame_bytes=cfg['frame_b'],
            wire_kb_per_img=cfg['frames_per_img'] * cfg['frame_b'] / 1024.0,
            header_overhead_pct=cfg['header_overhead_pct'],
            bnn_params=3697, pytorch_cpu_tile_us=med_us,
            pytorch_cpu_img_ms=med_us * m_tiles / 1000.0,
            native_tile_proxy_us=native_tile_ns / 1000.0,
            native_img_proxy_ms=native_tile_ns * m_tiles / 1e6,
        ))

        # Offline evaluation at 5%, 10%, 20%, 40%
        for keep in (0.05, 0.10, 0.20, 0.40):
            bm = np.zeros_like(act_te, dtype=bool)
            rm = np.zeros_like(act_te, dtype=bool)
            rng = np.random.default_rng(10001 + int(keep * 100))
            for i in range(len(test_im)):
                c = np.flatnonzero(act_te[i])
                k = max(1, int(np.floor(keep * len(c))))
                bm[i, c[np.argsort(-te_u16[i, c].astype(np.int32), kind='stable')[:k]]] = True
                rm[i, rng.permutation(c)[:k]] = True
            for method_name, mask_arr in (('BNN', bm), ('Random', rm)):
                mm = binary_metrics(test_y, eval_yolo_masks(receiver, test_im, mask_arr, ts))
                offline_rows.append(dict(tile_size=ts, keep=keep, method=method_name, **mm))

        # Network replay (1 s queue & 128 KiB queue, 3 seeds)
        # For 32x32 (frags=3), replicate each tile's score across its 3 MTU fragments;
        # a 32x32 tile is usable at receiver iff ALL 3 fragments arrive on time!
        if cfg['frags'] == 1:
            net_scores = te_u16
            frame_cost_ns = native_tile_ns
        else:
            net_scores = np.repeat(te_u16, cfg['frags'], axis=1)  # (N, 192)
            # BNN runs once per 32x32 tile (on fragment 0 -> spread evenly across 3 frags)
            frame_cost_ns = native_tile_ns // cfg['frags']

        for qbytes in (0, 131072):
            for pol in ('ordinary', 'fixed', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                accs, recs, bces, exqs, dels, p95s = [], [], [], [], [], []
                for b, sd in enumerate((10001, 10002, 10003)):
                    on_frames, summ = sim.run(
                        net_scores, frame_cost_ns, pol, sd, (11, 22, 33)[b],
                        queue_bytes=qbytes, tiles_per_obj=cfg['frames_per_img'], frame_bytes=cfg['frame_b'],
                    )
                    if cfg['frags'] == 1:
                        tile_mask = on_frames
                    else:
                        tile_mask = on_frames.reshape(len(test_im), m_tiles, cfg['frags']).all(axis=2)
                    mm = binary_metrics(test_y, eval_yolo_masks(receiver, test_im, tile_mask, ts))
                    accs.append(mm['accuracy']); recs.append(mm['fire_recall']); bces.append(mm['balanced_ce'])
                    exqs.append(summ['excess_queue']); dels.append(100.0 * float(tile_mask.mean()))
                    p95s.append(summ['e2e_delay_p95_ms'])
                net_rows.append(dict(
                    tile_size=ts, queue_bytes=qbytes, policy=pol,
                    accuracy=float(np.mean(accs)), fire_recall=float(np.mean(recs)),
                    balanced_ce=float(np.mean(bces)), excess_queue=float(np.mean(exqs)),
                    J=float(np.mean(bces) + np.mean(exqs)),
                    tile_delivery_pct=float(np.mean(dels)), e2e_delay_p95_ms=float(np.mean(p95s)),
                ))
        print(f'  [B2] Tile {ts}x{ts} finished in {time.monotonic()-t0:.1f}s', flush=True)

    save_csv(OUT / 'B2_tile_sizes_hw.csv', hw_rows)
    save_csv(OUT / 'B2_tile_sizes_offline.csv', offline_rows)
    save_csv(OUT / 'B2_tile_sizes_network.csv', net_rows)
    save_json(OUT / 'B2_tile_sizes.json', dict(hw=hw_rows, offline=offline_rows, network=net_rows))


def main():
    t0 = time.monotonic()
    _, images, active, y, splits = data(PILOT)
    receiver = teacher_model().to(DEVICE).eval()
    receiver.load_state_dict(torch.load(PILOT / 'artifacts/teacher.pt', weights_only=True, map_location=DEVICE)['state_dict'])
    receiver.fuse(verbose=False)
    sim = ReplayR3()

    run_exp_b1_cdf_shift(images, active, y, splits['test'], receiver, sim)
    run_exp_b2_tile_sizes(images, y, splits, receiver, sim)
    print(f'[GPU0 ALL DONE] Total elapsed: {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
