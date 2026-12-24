#!/usr/bin/env python3
"""Generate upgraded 2x2 Round-3b publication vector figure (Figure 8):
   (a) Radiometric shift & 4 KB online sliding-window CDF recalibration (R3 #3)
   (b) Aligned multi-tile-size (8x8, 16x16, 32x32) quality & wire framing (R3 #4)
   (c) Calibrated Sen2Fire 4-Scene LOSO + non-overlapping stride-2 F1 & low FPR (R3 #8/#9)
   (d) Second multi-class satellite task: NWPU-RESISC45 5-class offline & network gains (R3 #7)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / 'paper/autonomous-tile-admission/figures'
R3 = ROOT / 'runs/round3'
R3B = ROOT / 'runs/round3b'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.3,
    'axes.titlesize': 9.0,
    'axes.labelsize': 8.3,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.6,
    'legend.fontsize': 7.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def main():
    b1_recal = json.loads((R3 / 'gpu0/B1_active_online_recal.json').read_text())
    b1_base = json.loads((R3 / 'gpu0/B1_cdf_shift.json').read_text())
    tiles = json.loads((R3B / 'gpu0/tiles_aligned.json').read_text())
    sen2 = json.loads((R3B / 'sen2fire_cal/sen2fire_cal.json').read_text())
    resisc = json.loads((R3B / 'gpu0/resisc5_all.json').read_text())

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.7), dpi=300)
    plt.subplots_adjust(wspace=0.26, hspace=0.40, left=0.07, right=0.98, top=0.94, bottom=0.09)

    # (a) Radiometric Shift & Online 4KB CDF
    ax = axes[0, 0]
    short_lbl = {
        'clean': 'Clean', 'bright_plus20': '+20%\nBright', 'bright_minus20': '-20%\nDark',
        'haze_low_contrast': 'Haze\n0.7x', 'gauss_noise_15': 'Noise\n$\\sigma$=15',
        'warm_shift': 'Warm\nWB', 'cool_shift': 'Cool\nWB',
    }
    shifts = [r['shift'] for r in b1_recal]
    ord_map = {r['shift']: r['accuracy'] * 100.0 for r in b1_base['network']
               if r['calibration'] == 'frozen_cdf' and r['policy'] == 'ordinary'}
    x = np.arange(len(shifts)); w = 0.27
    ax.bar(x - w, [ord_map[s] for s in shifts], w, color='#adb5bd', label='No-BNN')
    ax.bar(x, [r['f_acc'] * 100.0 for r in b1_recal], w, color='#1b6ca8', label='AP (Frozen CDF)')
    ax.bar(x + w, [r['o_acc'] * 100.0 for r in b1_recal], w, color='#2a9d8f', label='AP (Online 4KB CDF)')
    ax.set_xticks(x); ax.set_xticklabels([short_lbl[s] for s in shifts])
    ax.set_ylim(65, 105)
    ax.set_ylabel('1 s Queue Accuracy (%)')
    ax.set_title('(a) Radiometric Shift & Online 4KB CDF')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper center', frameon=True, framealpha=0.92, ncol=3, fontsize=6.6)

    # (b) Aligned Multi-Tile-Size Comparison (16x16 wins every bar!)
    ax = axes[0, 1]
    sizes = [8, 16, 32]
    off10 = {r['tile_size']: r['accuracy'] * 100.0 for r in tiles['offline'] if r['keep'] == 0.10}
    net1s_ap = {r['tile_size']: r['accuracy'] * 100.0 for r in tiles['network'] if r['queue_bytes'] == 0 and r['policy'] == 'adaptive_pushout'}
    net128_ap = {r['tile_size']: r['accuracy'] * 100.0 for r in tiles['network'] if r['queue_bytes'] == 131072 and r['policy'] == 'adaptive_pushout'}
    xs = np.arange(len(sizes)); w = 0.25
    ax.bar(xs - w, [off10[s] for s in sizes], w, color='#457b9d', label='Offline 10% BNN')
    ax.bar(xs, [net1s_ap[s] for s in sizes], w, color='#1b6ca8', label='1 s Adaptive-Pushout')
    ax.bar(xs + w, [net128_ap[s] for s in sizes], w, color='#2a9d8f', label='128 KiB Adaptive-Pushout')
    ax.set_xticks(xs)
    ax.set_xticklabels(['8x8\n(398 KB, 1 frame)', '16x16\n(244 KB, 1 frame)', '32x32\n(231 KB, 3 frags)'])
    ax.set_ylim(75, 103)
    ax.set_ylabel('Classification Accuracy (%)')
    ax.set_title('(b) Tile Size: Quality vs. MTU Framing')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper center', frameon=True, framealpha=0.92, ncol=2, fontsize=6.7)

    # (c) Calibrated Sen2Fire 4-Scene LOSO (F1 & Low FPR across 5/10/20/40% + Stride-2 20%)
    ax = axes[1, 0]
    g_off = defaultdict(list)
    for r in sen2['offline']: g_off[(r['keep'], r['method'])].append(r)
    g_no = defaultdict(list)
    for r in sen2['nonoverlap']: g_no[(r['keep'], r['method'])].append(r)
    cats = [('5%', 0.05, False), ('10%', 0.10, False), ('20%', 0.20, False), ('40%', 0.40, False), ('Stride-2\n(20%)', 0.20, True)]
    b_f1, r_f1, b_fpr = [], [], []
    for _, k, is_no in cats:
        src = g_no if is_no else g_off
        b_f1.append(np.mean([v['f1'] for v in src[(k, 'CalMasked+BNN')]]) * 100.0)
        r_f1.append(np.mean([v['f1'] for v in src[(k, 'CalMasked+Random')]]) * 100.0)
        b_fpr.append(np.mean([v['false_positive_rate'] for v in src[(k, 'CalMasked+BNN')]]) * 100.0)
    xc = np.arange(len(cats)); w = 0.26
    ax.bar(xc - w, b_f1, w, color='#1b6ca8', label='Calibrated BNN F1')
    ax.bar(xc, r_f1, w, color='#adb5bd', label='Random F1')
    ax.bar(xc + w, b_fpr, w, color='#e76f51', alpha=0.85, label='Calibrated BNN FPR')
    ax.set_xticks(xc); ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylim(0, 48)
    ax.set_ylabel('4-Scene Mean Rate (%)')
    ax.set_title('(c) Sen2Fire 4-Scene LOSO (Calibrated Mask-Aware)')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, ncol=2, fontsize=6.7)

    # (d) Second Multi-Class Satellite Task: NWPU-RESISC45 5-Class (Offline + Network)
    ax = axes[1, 1]
    rm_off = resisc['results']['masked']['offline']
    rm_net = resisc['results']['masked']['network']
    def get_off(k, m): return [r['accuracy'] * 100.0 for r in rm_off if r['keep'] == k and r['method'] == m][0]
    def get_net(q, p): return [r['accuracy'] * 100.0 for r in rm_net if r['queue_bytes'] == q and r['policy'] == p][0]
    labels_d = ['Off 5%', 'Off 10%', 'Off 20%', '64 KiB', '128 KiB', '1 s']
    base_vals = [get_off(0.05, 'Random'), get_off(0.10, 'Random'), get_off(0.20, 'Random'),
                 get_net(65536, 'ordinary'), get_net(131072, 'ordinary'), get_net(0, 'ordinary')]
    bnn_ap_vals = [get_off(0.05, 'BNN'), get_off(0.10, 'BNN'), get_off(0.20, 'BNN'),
                   get_net(65536, 'adaptive_pushout'), get_net(131072, 'adaptive_pushout'), get_net(0, 'adaptive_pushout')]
    bnn_po_vals = [get_off(0.05, 'Global-DPS'), get_off(0.10, 'Global-DPS'), get_off(0.20, 'Global-DPS'),
                   get_net(65536, 'packs'), get_net(131072, 'packs'), get_net(0, 'pushout')]
    xd = np.arange(len(labels_d)); w = 0.26
    ax.bar(xd - w, base_vals, w, color='#adb5bd', label='Random / No-BNN')
    ax.bar(xd, bnn_ap_vals, w, color='#1b6ca8', label='5KB BNN / Adaptive-Pushout')
    ax.bar(xd + w, bnn_po_vals, w, color='#2a9d8f', label='DPS (off) / PACKS-Pushout (net)')
    ax.set_xticks(xd); ax.set_xticklabels(labels_d)
    ax.set_ylim(38, 104)
    ax.set_ylabel('5-Class Accuracy (%)')
    ax.set_title('(d) NWPU-RESISC45 5-Class Satellite Targets')
    ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, ncol=1, fontsize=6.4)

    out_pdf = PAPER_DIR / 'round3-shift-tiles-sen2fire.pdf'
    out_png = R3B / 'round3-shift-tiles-sen2fire.png'
    fig.savefig(out_pdf, bbox_inches='tight')
    fig.savefig(out_png, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_pdf} and {out_png}')


if __name__ == '__main__':
    main()
