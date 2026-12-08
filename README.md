# POETIC: Signal-Decoupled Online Utility Learning under Strategic and Privacy-Preserving Spatial Crowdsourcing

> **Anonymous Artifact Repository for Peer Review**
> In compliance with double-blind review and PVLDB reproducibility guidelines, all author-identifying metadata has been removed. This repository provides the complete simulation framework, dual-server cryptographic benchmarks, baselines, precomputed spatial context maps, audited experiment outputs, and figure generation scripts for **POETIC**.

---

## Overview

In dynamic spatial crowdsourcing (SC) platforms, online worker selection faces a **Privacy-Incentive-Learning trilemma**:
1. **Adversarial Feedback Coupling**: Strategic workers alternate between loss-leading bids and noisy/spoofed execution reports to bias online Multi-Armed Bandit (MAB) estimators.
2. **Privacy Leakage**: Worker bids and quality observations expose sensitive location mobility traces and private valuations.
3. **Non-Stationarity**: Spatiotemporal demand shifts dynamically, including abrupt global concept drift.

**POETIC** addresses this trilemma via four integrated mechanisms:
- **$\Phi$-Decoupled Online Utility Learning**: Breaks the feedback manipulation loop ($\hat{\mathcal{D}}_t^{\text{direct}} \approx 0$) by learning worker quality solely from sanitized execution signals.
- **Stability-Aware Reputation Engine (StabRep)**: Applies a running variance penalty ($\lambda$) alongside reputation momentum ($\eta_R, \eta_v$) to suppress oscillatory pumping-and-dumping arbitrage.
- **Two-Stage Oblivious Secure Top-$k$ (`SecTopK`)**: Reduces dual-server Secure Multi-Party Computation (2PC) sorting complexity from $\mathcal{O}(N \log^2 N)$ to $\mathcal{O}(M g \log^2 g + Mc \log^2(Mc))$, paired with Myerson critical-value settlement.
- **Epoch-Budgeted Differential Privacy**: Tracks worker-level privacy loss across $E=10$ epochs ($T_{\max}=50$, subsampling rate $p_{\text{audit}}=0.40$) under Rényi Differential Privacy (RDP) composition.

---

## Repository Structure

```text
POETIC_VLDB_Artifact/
├── README.md                     # Documentation and reproduction instructions
├── requirements.txt              # Python package dependencies
├── config.py                     # Global hyperparameters and relative data paths
├── worker.py                     # Worker lifecycle, drift dynamics, and adversarial strategies
├── poe_platform.py               # Core POETIC platform (Phi-decoupling, StabRep, DP, SecTopK)
├── protocols.py                  # Dual-server multi-stage selection and Myerson payment
├── baselines.py                  # Baselines (CW-C2UCB, Robust-CMAB, Truthful-DP-MAB, OPPS-adapted, PrivCO, Greedy, Random, Oracle)
├── metrics.py                    # Evaluation metrics (NSV, Dynamic Regret, CumEstErr, Jaccard stability)
├── data_loader.py                # Spatial trace and context-map loader
├── preprocess_tdrive.py          # Preprocessing script for raw Beijing T-Drive logs
├── run_vldb_all_experiments.py   # Unified simulation pipeline (Stages 1–4 + counterfactual CRN probe)
├── smpc_two_process_bench.py     # Real two-process TCP 2PC prototype benchmark (LAN & emulated WAN)
├── plot_vldb_all_figures.py      # Reproduces all paper plots into ./figures/
├── data/
│   ├── context_maps_nyc.pkl      # Precomputed NYC Taxi spatiotemporal context map (1.69 MB)
│   └── context_maps.pkl          # Precomputed Beijing T-Drive context map (7.38 MB)
└── results/
    ├── vldb_stage1.json          # Stage 1: Macro benchmarks, Table 3, stability & ablations
    ├── vldb_stage2.json          # Stage 2: Adversarial ratio sweeps & CRN counterfactual probe
    ├── vldb_stage3.json          # Stage 3: Reputation trajectories, contamination grid & privacy tradeoff
    ├── vldb_stage4.json          # Stage 4: Scalability sweeps & hyperparameter sensitivity
    └── vldb_2pc_real_bench.json  # Real two-process TCP 2PC LAN/WAN latency & communication logs
```

---

## Environment Setup

- **OS**: Linux, macOS, or Windows 10/11
- **Python**: 3.9+ (tested on Python 3.12)
- **Recommended Hardware**: Multi-core CPU (multi-process runner uses up to 6 worker processes by default) and $\ge 8\text{ GB}$ RAM.

Install dependencies inside a clean virtual environment:

```bash
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows PowerShell:
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

*(Note: On Windows with OpenBLAS/NumPy, `run_vldb_all_experiments.py` automatically sets `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` prior to multiprocessing to prevent thread oversubscription.)*

---

## Quick Verification

To verify the end-to-end simulation pipeline (`Oracle`, `POETIC`, `w/o Phi`, `CW-C2UCB`, and `Robust-CMAB`) together with the paired CRN counterfactual sensitivity probe ($\hat{\mathcal{D}}_t^{\text{direct}}$) in a few seconds:

```bash
python run_vldb_all_experiments.py --quick
```

To regenerate all publication figures immediately from the audited `./results/vldb_*.json` files:

```bash
python plot_vldb_all_figures.py
```

Generated `.pdf` and `.png` figures are written to `./figures/` (override with the `POETIC_FIG_DIR` environment variable if desired).

---

## Reproducing All Experiments

### 1. Full Experimental Suite (Stages 1–4)
All benchmark tables and multi-seed simulations (`NYC Taxi` and `T-Drive`, $T=5000$, $N=2000$, $k=20$) are executed via:

```bash
# Run all four stages sequentially (overwrites ./results/vldb_stage1..4.json)
python run_vldb_all_experiments.py --all

# Or run individual stages:
python run_vldb_all_experiments.py --stage 1   # Macro benchmarks, Table 3, stability, ablations
python run_vldb_all_experiments.py --stage 2   # Adversarial ratio sweeps + counterfactual CRN probe
python run_vldb_all_experiments.py --stage 3   # Reputation dynamics, contamination grid & privacy tradeoff
python run_vldb_all_experiments.py --stage 4   # Protocol efficiency & hyperparameter sensitivity
```

### 2. Real Two-Process TCP 2PC Prototype Benchmark
`smpc_two_process_bench.py` spawns two independent OS processes communicating over loopback TCP sockets using additive secret sharing over $\mathbb{Z}_{2^{64}}$, Beaver multiplication triples, and Batcher odd-even compare-and-swap networks under both LAN and emulated WAN (`1.0 ms` round-trip latency) conditions:

```bash
python smpc_two_process_bench.py
```

This writes real socket latency (ms), communication volume (MB), and Top-$k$ recall into `./results/vldb_2pc_real_bench.json`.

### 3. Plotting All Paper Figures
```bash
python plot_vldb_all_figures.py
```

---

## Datasets & Preprocessing

Precomputed spatial-temporal `(grid_cell_id, hour, importance/density)` maps (`context_maps_nyc.pkl` and `context_maps.pkl`) are included in `./data/` so all Stages 1–4 experiments run out of the box without downloading multi-gigabyte raw GPS archives.

For full trajectory preprocessing from raw public releases:
- **NYC Taxi Trip Records**: NYC Taxi & Limousine Commission ([TLC Trip Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)).
- **Beijing T-Drive Dataset**: Microsoft Research ([T-Drive Sample](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/)). Place raw `.txt` logs under `./data/raw_tdrive/` (or set `TDRIVE_RAW_DIR`) and run:

```bash
python preprocess_tdrive.py
```

---

## Default Hyperparameters (`config.py`)

| Parameter | Symbol | Default | Description |
| :--- | :--- | :--- | :--- |
| Operational Horizon | $T$ | `5000` | Total interaction rounds (concept drift at $t = 2500$) |
| Worker Pool Size | $N$ | `2000` | Registered worker pool size |
| Winner Quota | $k$ | `20` | Selected workers per round |
| Learning Rate | $\alpha_0$ | `0.15` | Quality tracking EMA step size |
| Exploration Ratio / Pool Factor | $\rho_{\text{exp}} / F$ | `0.05 / 3` | Exploration frequency and elite candidate multiplier |
| Reputation Learning Rates | $\eta_R / \eta_v$ | `0.15 / 0.20` | Reputation mean and variance update rates |
| Stability & Bonus Weights | $\lambda / \beta$ | `2.0 / 1.2` | Variance penalty and reputation bonus weights |
| DP Privacy Parameters | $\epsilon_{\text{step}}, T_{\max}, E, p_{\text{audit}}$ | `1.0, 50, 10, 0.40` | Per-step Laplace budget, participation cap, epochs, subsampling rate |
| Two-Stage Selection | $g / c$ | `50 / 10` | `SecTopK` subgroup size and finalists promoted per group |
