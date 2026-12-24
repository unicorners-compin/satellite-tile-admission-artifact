#!/usr/bin/env python3
"""Evaluate all Track A CPU trajectory masks through the exact frozen YOLO11n-cls receiver on node02."""
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

ROOT = Path('/tmp/round3_gpu/work')
sys.path.insert(0, str(ROOT / 'scripts'))
from fire_occlusion_experiment import data, metrics
from fire_occlusion_models import teacher_model, logits

PILOT = ROOT / 'reference/results/issue-1/fire-occlusion-pilot-20261005-v1'
NET_DIR = ROOT / 'runs/round3/network_cpu'
DEVICE = 'cuda:0'

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def main():
    t0 = time.monotonic()
    _, images, active, y, splits = data(PILOT)
    z = np.load(NET_DIR / 'masks_for_gpu.npz')
    test_ids = z['ids']
    test_y = y[test_ids]
    gpu_images = torch.from_numpy(images[test_ids].transpose(0, 3, 1, 2).copy()).to(DEVICE)

    model = teacher_model().to(DEVICE).eval()
    model.load_state_dict(torch.load(PILOT / 'artifacts/teacher.pt', weights_only=True, map_location=DEVICE)['state_dict'])
    model.fuse(verbose=False)

    packed = z['packed_masks']  # (T, 743, 32)
    records = json.loads((NET_DIR / 'cpu_trajectories.json').read_text())
    assert len(records) == len(packed)

    # Deduplicate (img_idx, mask_bytes) across all trajectories for blazing speed!
    cache = {}
    unique_keys = []
    traj_keys = []
    for t in range(len(packed)):
        row_keys = []
        for i in range(len(test_ids)):
            k = (i, packed[t, i].tobytes())
            row_keys.append(k)
            if k not in cache:
                cache[k] = None
                unique_keys.append(k)
        traj_keys.append(row_keys)

    print(f'[EVAL] {len(packed)} trajectories -> {len(unique_keys)} unique (img, mask) pairs', flush=True)
    with torch.inference_mode():
        for first in range(0, len(unique_keys), 256):
            batch = unique_keys[first:first + 256]
            idx = torch.tensor([k[0] for k in batch], device=DEVICE)
            bits = np.stack([np.unpackbits(np.frombuffer(k[1], np.uint8)) for k in batch])
            mask = torch.from_numpy(bits.reshape(-1, 16, 16)).to(DEVICE).repeat_interleave(16, 1).repeat_interleave(16, 2)
            x = gpu_images[idx].float().mul_(1.0 / 255.0) * mask[:, None]
            probs = logits(model, x).softmax(1)[:, 1].cpu().numpy()
            for k, pr in zip(batch, probs):
                cache[k] = float(pr)

    for t, rec in enumerate(records):
        probs = np.array([cache[k] for k in traj_keys[t]], dtype=np.float32)
        m = metrics(test_y, probs)
        ce_vec = -np.log(np.clip(np.where(test_y == 1, probs, 1.0 - probs), 1e-7, 1.0))
        bce = float(np.mean([ce_vec[test_y == c].mean() for c in (0, 1)]))
        pred = probs >= 0.5
        tp = int(((test_y == 1) & pred).sum())
        fp = int(((test_y == 0) & pred).sum())
        fn = int(((test_y == 1) & ~pred).sum())
        prec = tp / max(1, tp + fp); rec_v = tp / max(1, tp + fn)
        f1 = 2 * prec * rec_v / max(1e-12, prec + rec_v)
        exq = rec.get('excess_queue_hop_mean', rec['excess_queue'])
        rec.update(
            accuracy=m['accuracy'], balanced_accuracy=m['balanced_accuracy'],
            fire_recall=m['fire_recall'], false_positive_rate=m['false_positive_rate'],
            f1=float(f1), ce=float(ce_vec.mean()), balanced_ce=bce,
            J=float(bce + exq),
        )

    (NET_DIR / 'network_evaluated.json').write_text(json.dumps(records, indent=2) + '\n')
    keys = list(dict.fromkeys(k for r in records for k in r if not isinstance(r[k], list)))
    with (NET_DIR / 'network_evaluated.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(records)
    print(f'[EVAL DONE] Evaluated {len(records)} trajectories in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
