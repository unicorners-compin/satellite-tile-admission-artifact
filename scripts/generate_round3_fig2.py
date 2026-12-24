#!/usr/bin/env python3
"""Generate second Round-3 publication vector figure:
   (a) Frozen vs Online-Window CDF drift & accuracy under 7 radiometric shifts (R3 #3)
   (b) Multi-tile-size (8x8, 16x16, 32x32) accuracy & wire overhead tradeoff (R3 #4)
   (c) Sen2Fire 4-Scene LOSO (Scenes 1-4 + Non-Overlapping Mean) BNN vs Random (R3 #8/#9)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / 'paper/autonomous-tile-admission'
OUT_DIR = ROOT / 'runs/round3'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.3,
    'axes.titlesize': 9.0,
    'axes.labelsize': 8.3,
    'xtick.labelsize': 7.4,
    'ytick.labelsize': 7.6,
    'legend.fontsize': 7.1,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def main():
    b1_recal = json.loads((OUT_DIR / 'gpu0/B1_active_online_recal.json').read_text())
    b1_base = json.loads((OUT_DIR / 'gpu0/B1_cdf_shift.json').read_text())
    b2 = json.loads((OUT_DIR / 'gpu0/B2_tile_sizes.json').read_text())
    c1 = json.loads((OUT_DIR / 'gpu1/C1_sen2fire_loso.json').read_text())

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65), dpi=300)
    plt.subplots_adjust(wspace=0.30, left=0.055, right=0.985, top=0.87, bottom=0.22)

    # (a) Distribution Shift: Adaptive-Pushout (Frozen CDF vs Online 1024-tile CDF) vs No-BNN
    ax = axes[0]
    short_lbl = {
        'clean': 'Clean',
        'bright_plus20': '+20%\nBright',
        'bright_minus20': '-20%\nDark',
        'haze_low_contrast': 'Haze\n0.7x',
        'gauss_noise_15': 'Noise\n$\\sigma$=15',
        'warm_shift': 'Warm\nWB',
        'cool_shift': 'Cool\nWB',
    }
    shifts = [r['shift'] for r in b1_recal]
    ord_map = {r['shift']: r['accuracy'] * 100.0 for r in b1_base['network']
               if r['calibration'] == 'frozen_cdf' and r['policy'] == 'ordinary'}
    f_acc = [r['f_acc'] * 100.0 for r in b1_recal]
    o_acc = [r['o_acc'] * 100.0 for r in b1_recal]
    n_acc = [ord_map[s] for s in shifts]
    x = np.arange(len(shifts))
    w = 0.27
    ax.bar(x - w, n_acc, w, color='#adb5bd', label='No-BNN')
    ax.bar(x, f_acc, w, color='#1b6ca8', label='AP (Frozen CDF)')
    ax.bar(x + w, o_acc, w, color='#2a9d8f', label='AP (Online 4KB CDF)')
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[s] for s in shifts])
    ax.set_ylim(65, 106)
    ax.set_ylabel('1 s Queue Accuracy (%)')
    ax.set_title('(a) Radiometric Shift & CDF Stability')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper center', frameon=True, framealpha=0.92, ncol=2, fontsize=6.6)

    # (b) Multi-Tile-Size Comparison (8x8, 16x16, 32x32)
    ax = axes[1]
    sizes = [8, 16, 32]
    off10 = {r['tile_size']: r['accuracy'] * 100.0 for r in b2['offline'] if r['keep'] == 0.10 and r['method'] == 'BNN'}
    net1s_po = {r['tile_size']: r['accuracy'] * 100.0 for r in b2['network'] if r['queue_bytes'] == 0 and r['policy'] == 'pushout'}
    net128_ap = {r['tile_size']: r['accuracy'] * 100.0 for r in b2['network'] if r['queue_bytes'] == 131072 and r['policy'] == 'adaptive_pushout'}
    wire_kb = {r['tile_size']: r['wire_kb_per_img'] for r in b2['hw']}

    xs = np.arange(len(sizes))
    w = 0.25
    ax.bar(xs - w, [off10[s] for s in sizes], w, color='#457b9d', label='Offline 10% BNN')
    ax.bar(xs, [net1s_po[s] for s in sizes], w, color='#d62828', label='1 s Pushout')
    ax.bar(xs + w, [net128_ap[s] for s in sizes], w, color='#2a9d8f', label='128 KiB AP')
    ax.set_xticks(xs)
    ax.set_xticklabels([f'{s}x{s}\n({wire_kb[s]:.0f} KB,\n{"3 frags" if s==32 else "1 frame"})' for s in sizes])
    ax.set_ylim(75, 104)
    ax.set_ylabel('Classification Accuracy (%)')
    ax.set_title('(b) Tile Size: Quality vs. Wire Framing')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper center', frameon=True, framealpha=0.92, ncol=2, fontsize=6.6)

    # (c) Sen2Fire 4-Scene LOSO (10% offline Accuracy & FPR Reduction)
    ax = axes[2]
    sc_list = [1, 2, 3, 4]
    bnn_acc = []
    rnd_acc = []
    bnn_fpr = []
    rnd_fpr = []
    for sc in sc_list:
        rb = [r for r in c1['offline'] if r['test_scene'] == sc and r['keep'] == 0.10 and r['method'] == 'MaskedRecv+BNN'][0]
        rr = [r for r in c1['offline'] if r['test_scene'] == sc and r['keep'] == 0.10 and r['method'] == 'MaskedRecv+Random'][0]
        bnn_acc.append(rb['accuracy'] * 100.0)
        rnd_acc.append(rr['accuracy'] * 100.0)
        bnn_fpr.append(rb['false_positive_rate'] * 100.0)
        rnd_fpr.append(rr['false_positive_rate'] * 100.0)
    # Append Non-overlapping 4-scene mean
    no_b = [r for r in c1['nonoverlap'] if r['keep'] == 0.10 and r['method'] == 'MaskedRecv+BNN']
    no_r = [r for r in c1['nonoverlap'] if r['keep'] == 0.10 and r['method'] == 'MaskedRecv+Random']
    bnn_acc.append(float(np.mean([r['accuracy'] for r in no_b]) * 100.0))
    rnd_acc.append(float(np.mean([r['accuracy'] for r in no_r]) * 100.0))
    bnn_fpr.append(float(np.mean([r['false_positive_rate'] for r in no_b]) * 100.0))
    rnd_fpr.append(float(np.mean([r['false_positive_rate'] for r in no_r]) * 100.0))

    xc = np.arange(5)
    w = 0.20
    ax.bar(xc - 1.5 * w, bnn_acc, w, color='#1b6ca8', label='BNN Acc.')
    ax.bar(xc - 0.5 * w, rnd_acc, w, color='#90be6d', label='Random Acc.')
    ax.bar(xc + 0.5 * w, bnn_fpr, w, color='#e76f51', alpha=0.85, label='BNN FPR')
    ax.bar(xc + 1.5 * w, rnd_fpr, w, color='#d62828', alpha=0.55, hatch='//', edgecolor='#9d0208', label='Random FPR')
    ax.set_xticks(xc)
    ax.set_xticklabels(['Sc. 1', 'Sc. 2', 'Sc. 3', 'Sc. 4', 'Stride-2\nMean'])
    ax.set_ylim(0, 103)
    ax.set_ylabel('Rate (%) at 10% Retention')
    ax.set_title('(c) Sen2Fire 4-Scene LOSO (Masked Recv.)')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, ncol=2, fontsize=6.4)

    out_pdf = PAPER_DIR / 'round3-shift-tiles-sen2fire.pdf'
    out_png = OUT_DIR / 'round3-shift-tiles-sen2fire.png'
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_png, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_pdf} and {out_png}')


if __name__ == '__main__':
    main()
