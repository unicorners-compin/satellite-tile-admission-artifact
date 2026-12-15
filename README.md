# In-Network Task-Aware Tile Admission for Satellite Image Delivery

Reproducibility artifact for the manuscript *"In-Network Task-Aware Tile Admission for Satellite Image Delivery"* (Guangcheng Qin, Zhiyuan Ren, Yuehan Li, Wenchi Cheng; *Electronics*, Manuscript ID `electronics-4768314`).

## What This Repository Contains

1. **Compact 5 KB Tile-Local BNN Scorer (`src/tile_bnn_native.c`, `models/`)**
   - Unmodified 3,697-parameter binary convolutional scorer (`9 -> 16 -> 16` + mean/max pool + 32-feature linear head + 1,000-cutpoint training-CDF table), serialized to **5,096 B**.
   - Supports x86-64 (AVX-512 VPOPCNTDQ / POPCNT / portable SWAR) and ARM64 (native / portable SWAR).
   - Includes all three 5,096 B packed binaries (`models/sen2fire-swir-bnn.bin` trained on CC BY 4.0 Sen2Fire B12/B11/B4, `models/visible-staged22-bnn.bin`, and `models/masked-paired-bnn.bin` paired to Masked-YOLO) plus the Sen2Fire PyTorch checkpoint (`models/sen2fire-swir-bnn-best.pt`) and SHA-256 checksums (`models/SHA256SUMS`).

2. **Pluggable Multi-Backend C Replay Engine (`src/node_period_replay.c`, `include/`)**
   - Shared single-tile score interface driving all 8 evaluated policies under identical byte caps and virtual service traces:
     - `No-BNN ordinary` (FIFO, score-blind)
     - `Fixed Gate` ($\tau=750$)
     - `Adaptive Curve` (monotonic capacity-to-threshold curve)
     - `Adaptive-Smooth` (label-free asymmetric EWMA + backlog backpressure + CDF survival law)
     - `AIFO` (sliding-window rank admission to FIFO)
     - `PACKS` (software partitioned strict-priority approximation)
     - `Score-Aware Pushout`
     - `Adaptive-Pushout` (smooth pre-queue gate + score-aware pushout)
   - Includes opt-in deadline-based queue dropping (`pr_deadline_drop`) and unit self-tests (`src/node_period_replay_selftest.c`).

3. **Portable Hardware & $O(1)$ Bucket Queue Benchmark (`bench/bench_bnn_and_bucket.c`)**
   - Benchmarks single-tile BNN inference + CDF mapping on any Linux x86-64 or ARM64 host.
   - Verifies exact step-by-step victim equivalence and scaling of the $O(1)$ two-level bitmap bucket queue against $O(N)$ linear scan for $N \in \{8, 16, 64, 128, 512, 1024, 4096\}$.

4. **Experiment Scripts, Starlink-Derived Trace & Verified Summary Tables (`scripts/`, `traces/`, `results/`)**
   - `results/stage1_network/`: Paired 8-backend regime matrices (`8–128 KiB` + 1 s queue), deadline-drop deltas, dwell sweeps (`127–8,009 ms`), out-of-range & scaled Starlink traces, observation noise/lag sweeps, and exact $\lambda$-Pareto crossovers.
   - `results/stage2_ml/`: Masked-YOLO offline, paired-retraining (`masked-paired-*.csv`), and network summaries.
   - `results/stage2_sen2fire_swir/`: Official Sen2Fire scene split lists (`train`/`val`/`test`), band preprocessing contract (`B12/B11/B4`, `DN/3000`), full-image, offline retention, and complete 72-trajectory (64 KiB, 128 KiB, and 1 s queue) network replay summaries.
   - `results/stage2_hardware/`: Measured x86-64 (Xeon 8455C, Xeon 6248R) and ARM64 DPU (two Marvell OCTEON TX2 boards) timings, bucket-vs-scan scaling, and clearly labeled analytical onboard projections.

## Quick Start (Build, Self-Test & Benchmark)

Requires `gcc` (C11) and standard math library (`-lm`). No GPU or external dataset is required for the C replay self-test and hardware/bucket benchmark:

```bash
make all
make test
make bench
```

## Reproducing the Public Sen2Fire SWIR Experiment

1. Download the public **Sen2Fire** dataset from Zenodo (Record `10881058`, CC BY 4.0, Xu et al. 2024) into `./data/sen2fire` (or set `SEN2FIRE_DIR=/path/to/sen2fire`).
2. Verify the official scene splits in `results/stage2_sen2fire_swir/sen2fire-official-{train,val,test}.txt` and band contract in `models/sen2fire-band-contract.json` (`[B12, B11, B4]`, `round(255 * clip(DN / 3000, 0, 1))`, bilinear resize to `256x256`).
3. Run `scripts/run_major_stage2_sen2fire_swir.py` in a PyTorch + Ultralytics environment.

## Data Licensing & Ethical Redistribution Boundaries

| Component | License / Status | Notes |
|---|---|---|
| C/Python code, configs, result CSV/JSON summaries | MIT License (`LICENSE`) | Freely reusable with attribution. |
| Sen2Fire SWIR BNN weights & split contracts | Derived from CC BY 4.0 (Sen2Fire, Zenodo 10881058) | Download raw Sentinel-2 patches from Zenodo. |
| `traces/starlink-scaled-trace.csv` | CC BY-SA 4.0 (`traces/LICENSE-CC-BY-SA-4.0.txt`) | Derived from Laniewski et al. (TMA 2024); share-alike applies. |
| Legacy 4,469 visible-light fire/non-fire images | **Excluded (NOT redistributed)** | Upstream image provenance/license is unverified; only the 5,096 B packed BNN weights and aggregate metric tables are provided. |

## Contact

Correspondence: Zhiyuan Ren (`zyren@xidian.edu.cn`), School of Telecommunications Engineering, Xidian University.
