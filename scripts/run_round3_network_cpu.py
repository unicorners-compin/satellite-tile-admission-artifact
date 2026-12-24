#!/usr/bin/env python3
"""Round-3 CPU C Network Experiments (R3 #1, #2, #5, #6).
Generates exact C-simulator trajectories and exports all unique masks to
runs/round3/network_cpu/masks_for_gpu.npz for frozen YOLO11n-cls evaluation on node02.
"""
import ctypes as C
import csv
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/round3/network_cpu'
BASE = ROOT / 'reference/results/issue-1'
CURVES = BASE / 'tile-threshold-curve-20261008-v2/artifacts'
STAGE1 = ROOT / 'runs/major-revision/stage1_network'

POLICIES = ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'aifo', 'packs', 'pushout', 'adaptive_pushout')
MODES = dict(curve=0, fixed=1, ordinary=2, pushout=3, aifo=4, packs=5, adaptive_smooth=6, adaptive_pushout=7)
RATES = (2500000, 1000000, 500000, 200000, 2500000)
STAT_KEYS = ('offered', 'threshold_drops', 'transmitted', 'pending', 'incoming_drops',
             'random_evictions', 'score_evictions', 'resize_drops', 'nonfull_threshold_drops')


class ReplayR3:
    def __init__(self, path=ROOT / 'build/node_period_replay_r3.so'):
        l = self.l = C.CDLL(str(path))
        u = C.c_uint64
        p = C.c_void_p
        l.r3_deadline_drop.argtypes = [C.c_int]
        l.r3_queue_override.argtypes = [u]
        l.r3_smooth_params.argtypes = [C.c_double, C.c_double, C.c_double]
        l.r3_tile_geometry.argtypes = [C.c_uint, C.c_uint]
        l.r3_set_delay.argtypes = [u]
        l.r3_extra.argtypes = [p]
        l.r3_reset.argtypes = [C.c_uint, p, u, u, C.c_int, C.c_uint16, p, p]
        l.r3_observe_state.argtypes = [u, p]
        l.r3_finish.argtypes = [u, p, p, p, p, p, p]
        l.r3_run_packets.argtypes = [C.c_uint, p, p, p, p, C.c_uint, p, p, C.c_uint, p, p]
        l.r3_physical.argtypes = [u, u]
        l.r3_control_observation.argtypes = [u, u]
        l.r3_offer_one.argtypes = [C.c_uint, C.c_uint, C.c_uint16, u]

    def run_single(self, scores, costs, policy, seed, curve_seed, physical,
                   queue_bytes=0, drop_mode=0, sigma=0.0, lag_ms=0,
                   T_s=1.0, D_s=0.25, H_s=0.75, delay_ns=20000000,
                   tiles_per_obj=256, frame_bytes=974):
        n = len(scores)
        mode = MODES[policy]
        curve = json.loads((CURVES / f'curve-{curve_seed}.json').read_text())
        starts = np.arange(n, dtype=np.uint64) * 10**9
        logs = np.log2(np.asarray(curve['capacities'], np.float64))
        tau = np.asarray(curve['thresholds'], np.uint16)

        self.l.r3_tile_geometry(tiles_per_obj, frame_bytes)
        self.l.r3_smooth_params(T_s, D_s, H_s)
        self.l.r3_deadline_drop(drop_mode)
        self.l.r3_queue_override(queue_bytes)
        self.l.r3_set_delay(delay_ns)
        self.l.r3_reset(n, starts.ctypes.data, int(physical[1][0]), seed, mode, 750,
                        logs.ctypes.data, tau.ctypes.data)

        releases = starts[:, None] + np.arange(tiles_per_obj, dtype=np.uint64) * 1000000
        cumulative = np.cumsum(np.zeros_like(costs) if mode == 2 else costs, dtype=np.uint64).ravel()
        previous = np.r_[np.uint64(0), cumulative[:-1]]
        ready = cumulative + np.maximum.accumulate(
            releases.ravel().astype(np.int64) - previous.astype(np.int64)).astype(np.uint64)
        obj_ids = np.repeat(np.arange(n, dtype=np.uint32), tiles_per_obj)
        tile_ids = np.tile(np.arange(tiles_per_obj, dtype=np.uint32), n)
        sc_flat = np.ascontiguousarray(scores.ravel(), dtype=np.uint16)

        finish = n * 10**9
        pt, pr = physical
        ct = np.arange(17000000, finish + 1, 200000000, dtype=np.uint64) if mode in (0, 6, 7) else np.zeros(0, np.uint64)
        lag = int(lag_ms) * 1000000
        ix = np.searchsorted(pt, np.maximum(0, ct.astype(np.int64) - lag), side='right') - 1
        obs = pr[ix].astype(np.float64)
        if sigma > 0:
            obs *= np.exp(np.random.default_rng(seed + 941).normal(-sigma * sigma / 2, sigma, len(obs)))
        obs = np.maximum(1, np.rint(obs)).astype(np.uint64)

        self.l.r3_run_packets(
            sc_flat.size, obj_ids.ctypes.data, tile_ids.ctypes.data,
            ready.ctypes.data, sc_flat.ctypes.data,
            len(pt), pt.ctypes.data, pr.ctypes.data,
            len(ct), ct.ctypes.data, obs.ctypes.data,
        )
        return self._collect(n, tiles_per_obj, starts, releases, finish)

    def run_multihop(self, scores, costs, policy, seed, curve_seed, hop_physicals,
                     queue_bytes=0, drop_mode=0, delay_per_hop_ns=20000000):
        n = len(scores)
        tpo = scores.shape[1]
        mode = MODES[policy]
        curve = json.loads((CURVES / f'curve-{curve_seed}.json').read_text())
        starts = np.arange(n, dtype=np.uint64) * 10**9
        logs = np.log2(np.asarray(curve['capacities'], np.float64))
        tau = np.asarray(curve['thresholds'], np.uint16)
        finish = n * 10**9

        releases = starts[:, None] + np.arange(tpo, dtype=np.uint64) * 1000000
        # Hop 1 arrival timestamps include BNN scoring cost once at ingress relay.
        cumulative = np.cumsum(np.zeros_like(costs) if mode == 2 else costs, dtype=np.uint64).ravel()
        previous = np.r_[np.uint64(0), cumulative[:-1]]
        cur_ready = cumulative + np.maximum.accumulate(
            releases.ravel().astype(np.int64) - previous.astype(np.int64)).astype(np.uint64)
        cur_obj = np.repeat(np.arange(n, dtype=np.uint32), tpo)
        cur_tile = np.tile(np.arange(tpo, dtype=np.uint32), n)
        cur_score = np.ascontiguousarray(scores.ravel(), dtype=np.uint16)

        hop_excess = []
        last_res = None
        for h, physical in enumerate(hop_physicals):
            pt, pr = physical
            self.l.r3_tile_geometry(tpo, 974)
            self.l.r3_smooth_params(1.0, 0.25, 0.75)
            self.l.r3_deadline_drop(drop_mode)
            self.l.r3_queue_override(queue_bytes)
            self.l.r3_set_delay(delay_per_hop_ns)
            self.l.r3_reset(n, starts.ctypes.data, int(pr[0]), seed + h * 17, mode, 750,
                            logs.ctypes.data, tau.ctypes.data)
            ct = np.arange(17000000, finish + 1, 200000000, dtype=np.uint64) if mode in (0, 6, 7) else np.zeros(0, np.uint64)
            ix = np.searchsorted(pt, ct, side='right') - 1
            obs = pr[ix].astype(np.uint64)
            self.l.r3_run_packets(
                cur_score.size, cur_obj.ctypes.data, cur_tile.ctypes.data,
                cur_ready.ctypes.data, cur_score.ctypes.data,
                len(pt), pt.ctypes.data, pr.ctypes.data,
                len(ct), ct.ctypes.data, obs.ctypes.data,
            )
            res = self._collect(n, tpo, starts, releases, finish)
            hop_excess.append(res['summary']['excess_queue'])
            last_res = res
            # Feed transmitted packets arriving within simulation horizon into next hop sorted by arrival time.
            rx_flat = res['rx_ns'].ravel()
            tx_idx = np.flatnonzero((rx_flat > 0) & (rx_flat <= finish))
            order = np.argsort(rx_flat[tx_idx], kind='stable')
            tx_idx = tx_idx[order]
            cur_obj = (tx_idx // tpo).astype(np.uint32)
            cur_tile = (tx_idx % tpo).astype(np.uint32)
            cur_ready = np.ascontiguousarray(rx_flat[tx_idx], dtype=np.uint64)
            cur_score = np.ascontiguousarray(scores.ravel()[tx_idx], dtype=np.uint16)

        last_res['summary']['excess_queue_hop_mean'] = float(np.mean(hop_excess))
        last_res['summary']['excess_queue_hop_max'] = float(np.max(hop_excess))
        last_res['summary']['excess_queue_hop_sum'] = float(np.sum(hop_excess))
        last_res['summary']['hop_excess_list'] = hop_excess
        return last_res

    def _collect(self, n, tpo, starts, releases, finish):
        shape = (n, tpo)
        mask = np.zeros(shape, np.uint8)
        rx = np.zeros(shape, np.uint64)
        wait = np.zeros(shape, np.uint64)
        why = np.zeros(shape, np.uint8)
        stats = np.zeros(9, np.uint64)
        pressure = C.c_double()
        extra = np.zeros(1, np.uint64)
        self.l.r3_finish(finish, mask.ctypes.data, rx.ctypes.data, wait.ctypes.data,
                         why.ctypes.data, stats.ctypes.data, C.byref(pressure))
        self.l.r3_extra(extra.ctypes.data)
        tx = rx > 0
        on = mask.astype(bool)
        late = tx & ~on
        total = n * tpo

        def latency(x, m):
            return (float(x[m].mean() / 1e6), float(np.quantile(x[m], 0.95) / 1e6)) if m.any() else (None, None)

        qw = latency(wait, tx)
        e2e = latency(rx.astype(np.int64) - releases.astype(np.int64), tx)
        summary = {
            **dict(zip(STAT_KEYS, map(int, stats))),
            'deadline_drops': int(extra[0]),
            'delivery_pct': 100.0 * float(on.mean()),
            'wire_tx_pct': 100.0 * float(tx.mean()),
            'late_pct': 100.0 * float(late.mean()),
            'deadline_drop_pct': 100.0 * int(extra[0]) / total,
            'queue_wait_mean_ms': qw[0], 'queue_wait_p95_ms': qw[1],
            'e2e_delay_mean_ms': e2e[0], 'e2e_delay_p95_ms': e2e[1],
            'excess_queue': pressure.value / 0.75,
            'excess_queue_seconds': pressure.value,
            'zero_receive_images': int((on.sum(1) == 0).sum()),
        }
        return dict(masks=mask, rx_ns=rx, summary=summary)

    def run_step_response(self, scores, costs):
        """Log 50 ms step-response trace for 2.5 -> 0.2 -> 2.5 Mbps step change."""
        n = 30
        sc = scores[:n]
        co = costs[:n]
        starts = np.arange(n, dtype=np.uint64) * 10**9
        curve = json.loads((CURVES / 'curve-11.json').read_text())
        logs = np.log2(np.asarray(curve['capacities'], np.float64))
        tau = np.asarray(curve['thresholds'], np.uint16)
        pt = np.array([0, 6 * 10**9, 16 * 10**9], dtype=np.uint64)
        pr = np.array([2500000, 200000, 2500000], dtype=np.uint64)
        rows = []
        for pol in ('curve', 'adaptive_smooth', 'adaptive_pushout', 'pushout'):
            mode = MODES[pol]
            self.l.r3_tile_geometry(256, 974)
            self.l.r3_smooth_params(1.0, 0.25, 0.75)
            self.l.r3_deadline_drop(0)
            self.l.r3_queue_override(0)
            self.l.r3_set_delay(20000000)
            self.l.r3_reset(n, starts.ctypes.data, int(pr[0]), 10001, mode, 750,
                            logs.ctypes.data, tau.ctypes.data)
            releases = starts[:, None] + np.arange(256, dtype=np.uint64) * 1000000
            cumulative = np.cumsum(co, dtype=np.uint64).ravel()
            previous = np.r_[np.uint64(0), cumulative[:-1]]
            ready = cumulative + np.maximum.accumulate(
                releases.ravel().astype(np.int64) - previous.astype(np.int64)).astype(np.uint64)
            sc_flat = sc.ravel()
            ct = np.arange(17000000, n * 10**9 + 1, 200000000, dtype=np.uint64) if mode in (0, 6, 7) else np.zeros(0, np.uint64)
            sample_t = np.arange(0, n * 10**9 + 1, 50000000, dtype=np.uint64)
            a = b = c = s = 0
            st = np.zeros(6, dtype=np.float64)
            while a < sc_flat.size or b < len(pt) or c < len(ct) or s < len(sample_t):
                t = ready[a] if a < sc_flat.size else (1 << 62)
                if c < len(ct) and ct[c] <= t: t = ct[c]
                if b < len(pt) and pt[b] <= t: t = pt[b]
                if s < len(sample_t) and sample_t[s] <= t: t = sample_t[s]
                if b < len(pt) and pt[b] <= t:
                    self.l.r3_physical(int(pt[b]), int(pr[b])); b += 1
                elif c < len(ct) and ct[c] <= t:
                    ix = int(np.searchsorted(pt, ct[c], side='right')) - 1
                    self.l.r3_control_observation(int(ct[c]), int(pr[ix])); c += 1
                elif a < sc_flat.size and ready[a] <= t:
                    self.l.r3_offer_one(int(a // 256), int(a % 256), int(sc_flat[a]), int(ready[a])); a += 1
                else:
                    self.l.r3_observe_state(int(sample_t[s]), st.ctypes.data)
                    rows.append(dict(policy=pol, time_s=float(sample_t[s]) / 1e9,
                                     rate_mbps=st[0] / 1e6, c_hat_mbps=st[1] / 1e6,
                                     threshold=st[2], queue_bytes=st[3],
                                     queue_limit=st[4], queue_delay_s=st[5]))
                    s += 1
        return rows


def regular_trace(n, dwell=4000, rates=RATES, phase=127):
    finish = n * 10**9
    pt = np.r_[np.uint64(0), np.arange(phase * 1000000, finish + 1, dwell * 1000000, dtype=np.uint64)]
    pr = np.asarray([rates[0]] + [rates[i % len(rates)] for i in range(1, len(pt))], np.uint64)
    return pt, pr


def load_starlink(n, shift=0):
    rows = list(csv.DictReader((STAGE1 / 'starlink-scaled-trace.csv').open()))
    vals = np.array([float(r['scaled_mbps']) for r in rows], dtype=np.float64)
    vals = np.roll(vals, shift)[:n]
    return np.arange(n, dtype=np.uint64) * 10**9, np.rint(vals * 1e6).astype(np.uint64)


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(STAGE1 / 'native-test-profile.npz') as z:
        ids = z['ids']; scores = z['scores']; costs = z['costs']
    n = len(ids)
    assert n == 743
    order = np.random.default_rng(1730).permutation(n)
    ids = np.ascontiguousarray(ids[order])
    scores = np.ascontiguousarray(scores[order])
    costs = np.ascontiguousarray(costs[order])
    sim = ReplayR3()
    main_trace = regular_trace(n, dwell=4000, rates=RATES, phase=127)
    sl_trace = load_starlink(n, shift=0)

    records = []
    masks_list = []

    def add_run(exp, meta, res):
        row = dict(experiment=exp, idx=len(records), **meta, **res['summary'])
        records.append(row)
        masks_list.append(np.packbits(res['masks'], axis=1))

    # ------------------------------------------------------------------
    # A0: Step-response stability trace (R3 #1)
    # ------------------------------------------------------------------
    print('[A0] Running step-response stability trace...', flush=True)
    step_rows = sim.run_step_response(scores, costs)
    with (OUT / 'A0-step-response.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(step_rows[0].keys())); w.writeheader(); w.writerows(step_rows)

    # ------------------------------------------------------------------
    # A1: Deadline-drop transmission-time comparison (R3 #6)
    # Compare drop_mode 0 (none), 1 (prop-only 20ms), 2 (tok-wait+prop), 3 (wire-ser+tok+prop)
    # on main 1s queue, 128 KiB, and Starlink 1s queue across key policies
    # ------------------------------------------------------------------
    print('[A1] Running transmission-time-aware deadline-drop sweep (R3 #6)...', flush=True)
    for trace_name, tr in (('main', main_trace), ('starlink', sl_trace)):
        for qbytes in (0, 131072):
            for dm in (0, 1, 2, 3):
                for pol in ('ordinary', 'fixed', 'curve', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
                    for b, seed in enumerate((10001, 10002, 10003)):
                        res = sim.run_single(scores, costs, pol, seed, (11, 22, 33)[b], tr,
                                             queue_bytes=qbytes, drop_mode=dm)
                        add_run('A1_deadline_tx', dict(trace=trace_name, queue_bytes=qbytes,
                                                       drop_mode=dm, policy=pol, seed=seed,
                                                       curve_seed=(11, 22, 33)[b]), res)

    # ------------------------------------------------------------------
    # A2a: Controller parameter sensitivity T, D, H (R3 #1)
    # ------------------------------------------------------------------
    print('[A2a] Running Adaptive-Smooth / Adaptive-Pushout parameter sensitivity (R3 #1)...', flush=True)
    param_grid = [
        (1.0, 0.25, 0.75, 'default'),
        (0.5, 0.25, 0.75, 'T=0.5'), (2.0, 0.25, 0.75, 'T=2.0'),
        (1.0, 0.15, 0.75, 'D=0.15'), (1.0, 0.40, 0.75, 'D=0.40'),
        (1.0, 0.25, 0.50, 'H=0.50'), (1.0, 0.25, 1.00, 'H=1.00'),
    ]
    for qbytes in (0, 131072):
        for T_s, D_s, H_s, tag in param_grid:
            for pol in ('adaptive_smooth', 'adaptive_pushout'):
                for b, seed in enumerate((10001, 10002, 10003)):
                    res = sim.run_single(scores, costs, pol, seed, (11, 22, 33)[b], main_trace,
                                         queue_bytes=qbytes, T_s=T_s, D_s=D_s, H_s=H_s)
                    add_run('A2a_sensitivity', dict(queue_bytes=qbytes, tag=tag, T=T_s, D=D_s, H=H_s,
                                                    policy=pol, seed=seed, curve_seed=(11, 22, 33)[b]), res)

    # ------------------------------------------------------------------
    # A2b: Joint estimation noise sigma x feedback lag 2D matrix (R3 #1)
    # ------------------------------------------------------------------
    print('[A2b] Running joint sigma x lag 2D robustness matrix (R3 #1)...', flush=True)
    for sigma in (0.0, 0.1, 0.2, 0.3):
        for lag_ms in (0, 100, 250, 500):
            for pol in ('curve', 'adaptive_smooth', 'adaptive_pushout'):
                for b, seed in enumerate((10001, 10002, 10003)):
                    res = sim.run_single(scores, costs, pol, seed, (11, 22, 33)[b], main_trace,
                                         queue_bytes=0, sigma=sigma, lag_ms=lag_ms)
                    add_run('A2b_joint_noise_lag', dict(sigma=sigma, lag_ms=lag_ms,
                                                        policy=pol, seed=seed, curve_seed=(11, 22, 33)[b]), res)

    # ------------------------------------------------------------------
    # A2c: Complete dwell sweep INCLUDING Adaptive-Pushout at 127 ms..8009 ms (R3 #5)
    # ------------------------------------------------------------------
    print('[A2c] Running full dwell sweep including Adaptive-Pushout (R3 #5)...', flush=True)
    for dwell in (127, 253, 503, 1009, 2017, 4000, 8009):
        tr = regular_trace(n, dwell=dwell, rates=RATES, phase=127)
        for pol in ('fixed', 'curve', 'adaptive_smooth', 'pushout', 'adaptive_pushout'):
            for b, seed in enumerate((10001, 10002, 10003)):
                res = sim.run_single(scores, costs, pol, seed, (11, 22, 33)[b], tr, queue_bytes=0)
                add_run('A2c_dwell_full', dict(dwell_ms=dwell, policy=pol, seed=seed,
                                               curve_seed=(11, 22, 33)[b]), res)

    # ------------------------------------------------------------------
    # A3: True 2-hop and 3-hop cascaded bottlenecks (R3 #2)
    # Main trace (phase-shifted per hop) AND Starlink trace (shifted per hop)
    # ------------------------------------------------------------------
    print('[A3] Running 2-hop and 3-hop cascaded bottleneck replay (R3 #2)...', flush=True)
    multihop_scenarios = [
        ('2hop_main', [regular_trace(n, 4000, RATES, 127), regular_trace(n, 4000, RATES, 2127)]),
        ('3hop_main', [regular_trace(n, 4000, RATES, 127), regular_trace(n, 4000, RATES, 1460), regular_trace(n, 4000, RATES, 2793)]),
        ('2hop_starlink', [load_starlink(n, 0), load_starlink(n, 240)]),
        ('3hop_starlink', [load_starlink(n, 0), load_starlink(n, 240), load_starlink(n, 480)]),
    ]
    for sc_name, hops in multihop_scenarios:
        for qbytes in (0, 131072):
            for pol in POLICIES:
                for b, seed in enumerate((10001, 10002, 10003)):
                    res = sim.run_multihop(scores, costs, pol, seed, (11, 22, 33)[b], hops, queue_bytes=qbytes)
                    add_run('A3_multihop', dict(scenario=sc_name, hops=len(hops), queue_bytes=qbytes,
                                                policy=pol, seed=seed, curve_seed=(11, 22, 33)[b]), res)

    print(f'[CPU DONE] {len(records)} trajectories in {time.monotonic() - t0:.1f}s. Saving masks...', flush=True)
    packed_masks = np.stack(masks_list, axis=0)  # (N_traj, 743, 32) uint8
    np.savez_compressed(OUT / 'masks_for_gpu.npz', ids=ids, packed_masks=packed_masks)
    (OUT / 'cpu_trajectories.json').write_text(json.dumps(records, indent=2) + '\n')
    print(f'Saved {OUT / "masks_for_gpu.npz"} shape={packed_masks.shape}', flush=True)


if __name__ == '__main__':
    main()
