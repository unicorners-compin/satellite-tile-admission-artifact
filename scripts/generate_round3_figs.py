#!/usr/bin/env python3
"""Generate publication-quality vector figures for Round-3 revision (Track A)."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NET_DIR = ROOT / 'runs/round3/network_cpu'
PAPER_DIR = ROOT / 'paper/autonomous-tile-admission'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.titlesize': 9.2,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COLORS = {
    'adaptive_pushout': '#1b6ca8',
    'adaptive_smooth': '#2a9d8f',
    'pushout': '#d62828',
    'fixed': '#e76f51',
    'curve': '#7b2cbf',
    'packs': '#8d99ae',
    'aifo': '#bc6c25',
    'ordinary': '#495057',
}
LABELS = {
    'adaptive_pushout': 'Adaptive-Pushout',
    'adaptive_smooth': 'Adaptive-Smooth',
    'pushout': 'Pushout',
    'fixed': 'Fixed Gate',
    'curve': 'Curve',
    'packs': 'PACKS',
    'aifo': 'AIFO',
    'ordinary': 'No-BNN',
}


def mean_by(rows, keys, metric):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r[metric])
    return {k: float(np.mean(v)) for k, v in g.items()}


def main():
    rows = json.loads((NET_DIR / 'network_evaluated.json').read_text())
    step_rows = list(csv.DictReader((NET_DIR / 'A0-step-response.csv').open()))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)
    plt.subplots_adjust(wspace=0.28, hspace=0.38, left=0.07, right=0.97, top=0.93, bottom=0.09)

    # (a) Step-response queue delay + smooth threshold trajectory (2.5 -> 0.2 -> 2.5 Mbps)
    ax = axes[0, 0]
    ax.axvspan(6.0, 16.0, color='#f8d7da', alpha=0.32, label='0.2 Mbps step')
    for pol, ls in (('pushout', '--'), ('curve', '-.'), ('adaptive_smooth', '-')):
        sub = [r for r in step_rows if r['policy'] == pol]
        t = np.array([float(r['time_s']) for r in sub])
        qd = np.array([float(r['queue_delay_s']) for r in sub])
        # 1-second centered moving average (20 x 50ms samples) removes periodic 1 Hz image-burst sawtooth
        kernel = np.ones(20) / 20.0
        qd_avg = np.convolve(qd, kernel, mode='same')
        lw = 2.1 if pol == 'adaptive_smooth' else 1.5
        lbl = 'Adaptive-Smooth / -Pushout' if pol == 'adaptive_smooth' else LABELS[pol]
        ax.plot(t, qd_avg, linestyle=ls, linewidth=lw, color=COLORS[pol], label=lbl)
    ax.axhline(0.75, color='#6c757d', linestyle=':', linewidth=1.0, label='Target $T_q$=0.75 s')
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    sub_sm = [r for r in step_rows if r['policy'] == 'adaptive_smooth']
    ax2.plot([float(r['time_s']) for r in sub_sm], [float(r['threshold']) for r in sub_sm],
             color='#1b6ca8', linestyle=':', linewidth=1.6, label='Threshold $\\tau(t)$')
    ax2.set_ylabel('Threshold $\\tau(t)$', color='#1b6ca8')
    ax2.tick_params(axis='y', colors='#1b6ca8', labelsize=7.5)
    ax2.set_ylim(-50, 1180)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Simulation time (s)')
    ax.set_ylabel('1 s mean queue delay (s)')
    ax.set_title('(a) Step-Drop Stability ($2.5\\rightarrow 0.2\\rightarrow 2.5$ Mbps)')
    ax.grid(True, alpha=0.25, linewidth=0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', frameon=True, framealpha=0.92, ncol=2, fontsize=6.7)

    # (b) 2D Joint Observation Noise x Feedback Lag Heatmap for Adaptive-Pushout
    ax = axes[0, 1]
    sigmas = [0.0, 0.1, 0.2, 0.3]
    lags = [0, 100, 250, 500]
    a2b = [r for r in rows if r['experiment'] == 'A2b_joint_noise_lag' and r['policy'] == 'adaptive_pushout']
    acc_map = mean_by(a2b, ['sigma', 'lag_ms'], 'accuracy')
    exq_map = mean_by(a2b, ['sigma', 'lag_ms'], 'excess_queue')
    mat = np.array([[acc_map[(s, l)] * 100.0 for l in lags] for s in sigmas])
    im = ax.imshow(mat, cmap='YlGnBu', vmin=91.8, vmax=93.4, aspect='auto')
    ax.set_xticks(range(len(lags))); ax.set_xticklabels([f'{l} ms' for l in lags])
    ax.set_yticks(range(len(sigmas))); ax.set_yticklabels([f'{s:.1f}' for s in sigmas])
    ax.set_xlabel('Feedback lag (ms)')
    ax.set_ylabel('Capacity noise $\\sigma$')
    ax.set_title('(b) Joint Noise $\\times$ Lag (Adaptive-Pushout Acc. %)')
    for i, s in enumerate(sigmas):
        for j, l in enumerate(lags):
            val = mat[i, j]
            ex = exq_map[(s, l)]
            txt_c = 'white' if val > 92.75 else '#111111'
            ax.text(j, i, f'{val:.2f}%\n({ex:.3f})', ha='center', va='center', fontsize=7.0, color=txt_c, fontweight='bold')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7.2)

    # (c) Full Dwell Sweep (127 - 8009 ms) including Adaptive-Pushout
    ax = axes[1, 0]
    dwells = [127, 253, 503, 1009, 2017, 4000, 8009]
    a2c = [r for r in rows if r['experiment'] == 'A2c_dwell_full']
    d_acc = mean_by(a2c, ['policy', 'dwell_ms'], 'accuracy')
    for pol, mk in (('adaptive_pushout', 'o'), ('pushout', 's'), ('fixed', '^'), ('adaptive_smooth', 'D'), ('curve', 'v')):
        ys = [d_acc[(pol, d)] * 100.0 for d in dwells]
        lw = 2.0 if pol == 'adaptive_pushout' else 1.4
        ax.plot(dwells, ys, marker=mk, markersize=4.5, linewidth=lw, color=COLORS[pol], label=LABELS[pol])
    ax.set_xscale('log')
    ax.set_xticks(dwells); ax.set_xticklabels([str(d) for d in dwells])
    ax.set_ylim(76, 96.5)
    ax.set_xlabel('Link dwell time (ms, log scale)')
    ax.set_ylabel('Classification accuracy (%)')
    ax.set_title('(c) Fast-to-Slow Dwell Sweep (incl. Adaptive-Pushout)')
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc='lower right', frameon=True, framealpha=0.9, ncol=2)

    # (d) 1-Hop vs 2-Hop vs 3-Hop Starlink Cascaded Bottlenecks (1s queue)
    ax = axes[1, 1]
    a1_sl = [r for r in rows if r['experiment'] == 'A1_deadline_tx' and r['trace'] == 'starlink' and r['queue_bytes'] == 0 and r['drop_mode'] == 0]
    a3_2 = [r for r in rows if r['experiment'] == 'A3_multihop' and r['scenario'] == '2hop_starlink' and r['queue_bytes'] == 0]
    a3_3 = [r for r in rows if r['experiment'] == 'A3_multihop' and r['scenario'] == '3hop_starlink' and r['queue_bytes'] == 0]
    m1 = mean_by(a1_sl, ['policy'], 'accuracy')
    m2 = mean_by(a3_2, ['policy'], 'accuracy')
    m3 = mean_by(a3_3, ['policy'], 'accuracy')
    # Add 1-hop AIFO/PACKS/Fixed/Curve from stage1 1C.csv so all policies are shown cleanly across 1/2/3 hops
    c1_rows = [r for r in csv.DictReader((ROOT / 'runs/major-revision/stage1_network/1C.csv').open()) if r['trace'] == 'starlink_measured_scaled']
    m1_full = defaultdict(list)
    for r in c1_rows:
        m1_full[r['policy']].append(float(r['accuracy']))
    m1_all = {k: float(np.mean(v)) for k, v in m1_full.items()}

    hops = [1, 2, 3]
    for pol, mk in (('adaptive_pushout', 'o'), ('adaptive_smooth', 'D'), ('fixed', '^'), ('curve', 'v'), ('packs', 'P'), ('pushout', 's'), ('ordinary', 'x')):
        ys = [m1_all[pol] * 100.0, m2[(pol,)] * 100.0, m3[(pol,)] * 100.0]
        lw = 2.2 if pol in ('adaptive_pushout', 'adaptive_smooth', 'pushout') else 1.3
        ls = '--' if pol in ('pushout', 'ordinary') else '-'
        ax.plot(hops, ys, marker=mk, markersize=5.0, linewidth=lw, linestyle=ls, color=COLORS[pol], label=LABELS[pol])
    ax.set_xticks(hops); ax.set_xticklabels(['1-Hop\nStarlink', '2-Hop\nStarlink', '3-Hop\nStarlink'])
    ax.set_ylim(47, 99)
    ax.set_ylabel('End-to-end accuracy (%)')
    ax.set_title('(d) Multi-Hop Cascaded Starlink Bottlenecks')
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc='lower left', frameon=True, framealpha=0.9, ncol=2)

    out_pdf = PAPER_DIR / 'round3-stability-multihop.pdf'
    out_png = NET_DIR / 'round3-stability-multihop.png'
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_png, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_pdf} and {out_png}')


if __name__ == '__main__':
    main()
