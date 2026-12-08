# run_vldb_all_experiments.py
"""
Unified Master VLDB Experimental Suite for POETIC
=================================================
Executes all full-scale experiments (T=5000, N=2000, k=20) using the unified
refactored POETIC engine and competing baselines on NYC Taxi and Beijing T-Drive.
Designed with Windows-safe multiprocessing (OPENBLAS_NUM_THREADS=1, Pool=4).

Usage:
    python run_vldb_all_experiments.py --stage 1   # Table 3 + Fig 5 + Fig 8 + Fig 12
    python run_vldb_all_experiments.py --stage 2   # Fig 6 (Decoupling) + Fig 7 (Robustness)
    python run_vldb_all_experiments.py --stage 3   # Fig 9 (Rep) + Fig 10 (Contam) + Fig 11 (Privacy)
    python run_vldb_all_experiments.py --stage 4   # Fig 13 (Efficiency) + Fig 14 (Sensitivity)
    python run_vldb_all_experiments.py --all       # Run all stages sequentially
"""

import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
import time
import json
import math
import copy
import random
import pickle
import argparse
import multiprocessing as mp
import numpy as np

from config import Config
from worker import Worker
from poe_platform import POEPlatform
from baselines import (NonPrivateOptimal, POETICSlow, PrivCO,
                       OPPSAdapted, TruthfulDPMAB, RandomModel, RobustCMAB, CWC2UCB)
from metrics import Metrics

SEED = 42
os.makedirs('results', exist_ok=True)


def pre_sample_contexts(dataset_name, T=5000, seed=42):
    cfg = Config()
    mfile = cfg.NYC_CONTEXT_FILENAME if dataset_name.upper() == 'NYC' else cfg.CONTEXT_MAPS_FILENAME
    mpath = os.path.join(cfg.DATA_DIR, mfile)
    with open(mpath, 'rb') as f:
        cm = pickle.load(f)
    keys = sorted(set((k[0], k[1]) for k in cm.keys()))
    rng = random.Random(seed)
    ctxs = []
    for _ in range(T):
        k = rng.choice(keys)
        ctxs.append({
            'density': float(cm.get((k[0], k[1], 'density'), 1.0)),
            'importance': float(cm.get((k[0], k[1], 'importance'), 1.0)),
        })
    return ctxs


def build_workers(N, cfg, adv_ratio=0.30, adv_mode='mixed3'):
    workers = {wid: Worker(wid, cfg) for wid in range(N)}
    if adv_ratio <= 0.0:
        return workers
    n_adv = int(N * adv_ratio)
    if adv_mode == 'mixed3':
        n1 = n_adv // 3
        n2 = 2 * (n_adv // 3)
        for wid in range(n1):
            workers[wid].set_strategy('oscillatory')
        for wid in range(n1, n2):
            workers[wid].set_strategy('monotonic_decay')
        for wid in range(n2, n_adv):
            workers[wid].set_strategy('adaptive_br')
    elif adv_mode == 'pure_spoof':
        for wid in range(n_adv // 2):
            workers[wid].set_strategy('oscillatory')
        for wid in range(n_adv // 2, n_adv):
            workers[wid].set_strategy('monotonic_decay')
    elif adv_mode == 'strategic':
        for wid in range(n_adv // 2):
            workers[wid].set_strategy('adaptive_br')
        for wid in range(n_adv // 2, n_adv):
            workers[wid].set_strategy('utility_spoofer')
    return workers


def build_model(model_name, cfg, N):
    ids = list(range(N))
    if model_name in ('POETIC', 'POETIC (Full)', 'POETIC (Clean)'):
        return POEPlatform(cfg, ids, name='POETIC',
                           use_reputation=True, use_exploration=True,
                           use_decoupled_learning=True, use_stability_reputation=True)
    elif model_name == 'w/o StabRep':
        return POEPlatform(cfg, ids, name='w/o StabRep',
                           use_reputation=True, use_exploration=True,
                           use_decoupled_learning=True, use_stability_reputation=False)
    elif model_name == 'w/o Phi':
        return POEPlatform(cfg, ids, name='w/o Phi',
                           use_reputation=True, use_exploration=True,
                           use_decoupled_learning=False, use_stability_reputation=True)
    elif model_name == 'w/o Both':
        return POEPlatform(cfg, ids, name='w/o Both',
                           use_reputation=True, use_exploration=True,
                           use_decoupled_learning=False, use_stability_reputation=False)
    elif model_name == 'POETIC-slow':
        return POETICSlow(cfg, ids)
    elif model_name == 'Truthful-DP-MAB':
        return TruthfulDPMAB(cfg, ids)
    elif model_name == 'Robust-CMAB':
        return RobustCMAB(cfg, ids)
    elif model_name == 'CW-C2UCB':
        return CWC2UCB(cfg, ids)
    elif model_name == 'OPPS-adapted':
        return OPPSAdapted(cfg, ids)
    elif model_name == 'PrivCO':
        return PrivCO(cfg)
    elif model_name == 'Greedy':
        return POEPlatform(cfg, ids, name='Greedy',
                           use_reputation=False, use_exploration=False,
                           use_decoupled_learning=False, use_stability_reputation=False)
    elif model_name == 'Random':
        return RandomModel(cfg, ids)
    elif model_name == 'Oracle':
        return NonPrivateOptimal(cfg)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def _extract_quality_vector(model):
    if hasattr(model, 'worker_weights'):
        return model.worker_weights
    if hasattr(model, 'arms'):
        return {wid: a['estimated_value'] for wid, a in model.arms.items()}
    if hasattr(model, 'est_mean'):
        return model.est_mean
    if hasattr(model, 'est_qual'):
        return model.est_qual
    return None


def _wrap_probe_worker(w, wid, round_id, seed_base, bid_shift):
    orig_bid = w.make_bid

    def make_b(strategy=None, _fn=orig_bid, _sh=bid_shift):
        return max(0.02, _fn(strategy=strategy) + _sh)

    def gen_fb(payment, epsilon, allow_spoof=False, _w=w, _wid=wid, _r=round_id, _sb=seed_base):
        rng_p = np.random.Generator(np.random.PCG64(_sb + _r * 100003 + _wid))
        sig = _w.true_quality_norm
        if allow_spoof and _w.current_strategy != 'truthful':
            sig += rng_p.uniform(2.5, 4.0)
        if epsilon is None or epsilon == np.inf:
            return float(sig)
        scale = _w.config.LAPLACE_SENSITIVITY / float(epsilon)
        return float(sig + rng_p.laplace(0.0, scale))

    w.make_bid = make_b
    w.generate_feedback = gen_fb


def _worker_sim_task(task):
    """Unified simulation worker task executed inside ProcessPool."""
    (tag, dataset, model_name, seed, T, N, k, adv_ratio, adv_mode,
     dp_epsilon, cfg_overrides) = task

    random.seed(seed)
    np.random.seed(seed)

    cfg = Config()
    cfg.TOTAL_ROUNDS = T
    cfg.DEFAULT_NUM_WORKERS = N
    cfg.DEFAULT_NUM_WINNERS = k
    if cfg_overrides:
        for attr, val in cfg_overrides.items():
            setattr(cfg, attr, val)

    ctxs = pre_sample_contexts(dataset, T=T, seed=seed)
    workers = build_workers(N, cfg, adv_ratio=adv_ratio, adv_mode=adv_mode)
    model = build_model(model_name, cfg, N)

    step = max(1, T // 10)
    checkpoints = [step * j for j in range(1, 11)]
    cp_vals, cp_errs, cp_rvars = [], [], []
    dep_samples = []

    nsv_hist = model.net_social_value_history
    ee_hist = model.estimation_error_history

    for r in range(T):
        c = ctxs[r]
        for w in workers.values():
            w.update_state_for_round(c, None, r)
        active = [wid for wid, w in workers.items() if w.online_status > 0.5]
        if len(active) < k:
            if hasattr(model, '_record_empty_round'):
                model._record_empty_round()
            continue

        # Sample real counterfactual finite-difference coupling sensitivity
        # D_t = ||W_{t+1}(B_t + h*1) - W_{t+1}(B_t)||_1 / (k * h) under paired CRN noise
        do_probe = (tag == 's2_strat') and (r % 100 == 50) and (_extract_quality_vector(model) is not None)
        if do_probe:
            h_probe = 0.05
            py_s, np_s = random.getstate(), np.random.get_state()
            m0 = copy.deepcopy(model)
            m1 = copy.deepcopy(model)
            w0 = {wid: copy.copy(workers[wid]) for wid in active}
            w1 = {wid: copy.copy(workers[wid]) for wid in active}
            for wid in active:
                w0[wid].bid_history = list(workers[wid].bid_history)
                w1[wid].bid_history = list(workers[wid].bid_history)
                _wrap_probe_worker(w0[wid], wid, r, seed, 0.0)
                _wrap_probe_worker(w1[wid], wid, r, seed, h_probe)
            random.setstate(py_s); np.random.set_state(np_s)
            win0, _ = m0.run_round(r, active, w0, data_loader=None,
                                   dp_epsilon=dp_epsilon, num_winners=k)
            random.setstate(py_s); np.random.set_state(np_s)
            m1.run_round(r, active, w1, data_loader=None,
                         dp_epsilon=dp_epsilon, num_winners=k)
            random.setstate(py_s); np.random.set_state(np_s)
            if win0:
                q0 = _extract_quality_vector(m0)
                q1 = _extract_quality_vector(m1)
                dw = sum(abs(q1[wid] - q0[wid]) for wid in active)
                dep_samples.append(float(dw / (h_probe * len(win0))))

        winners, _ = model.run_round(r, active, workers, data_loader=None,
                                     dp_epsilon=dp_epsilon, num_winners=k)

        if (r + 1) in checkpoints:
            cp_vals.append(float(sum(nsv_hist)))
            cp_errs.append(float(sum(ee_hist) / len(ee_hist)) if ee_hist else 0.0)
            w_slice = nsv_hist[-50:]
            cp_rvars.append(float(np.var(w_slice)) if w_slice else 0.0)

    # Full rolling variance W=50 across all rounds
    rv_all = Metrics.calculate_rolling_variance(nsv_hist, window=50)
    mean_rvar = float(np.mean(rv_all)) if rv_all else 0.0
    max_t = max(model.total_privacy_counts.values()) if hasattr(model, 'total_privacy_counts') else 0
    manip = int(sum(getattr(model, 'manipulator_selection_history', [])))

    return {
        'tag': tag,
        'dataset': dataset,
        'model': model_name,
        'seed': seed,
        'N': N,
        'k': k,
        'adv_ratio': adv_ratio,
        'dp_epsilon': 'inf' if dp_epsilon == float('inf') else dp_epsilon,
        'final_val': float(sum(nsv_hist)),
        'mean_esterr': float(np.mean(ee_hist)) if ee_hist else 0.0,
        'mean_rvar': mean_rvar,
        'mean_rt_ms': float(np.mean(model.runtime_history)) if model.runtime_history else 0.0,
        'mean_comm_mb': float(np.mean(model.comm_cost_history)) if model.comm_cost_history else 0.0,
        'max_t': int(max_t),
        'manip_total': manip,
        'mean_dep': float(np.mean(dep_samples)) if dep_samples else 0.0,
        'cp_vals': cp_vals,
        'cp_errs': cp_errs,
        'cp_rvars': cp_rvars,
    }


def aggregate_runs(runs_list):
    keys_scalar = ['final_val', 'mean_esterr', 'mean_rvar', 'mean_rt_ms', 'mean_comm_mb', 'max_t', 'manip_total', 'mean_dep']
    out = {'num_runs': len(runs_list)}
    for k in keys_scalar:
        vals = [r[k] for r in runs_list]
        out[f'{k}_mean'] = float(np.mean(vals))
        out[f'{k}_std'] = float(np.std(vals))
    for k in ['cp_vals', 'cp_errs', 'cp_rvars']:
        arr = np.array([r[k] for r in runs_list])
        out[f'{k}_mean'] = np.mean(arr, axis=0).tolist()
        out[f'{k}_std'] = np.std(arr, axis=0).tolist()
    return out


def run_parallel_tasks(tasks, desc, pool_size=6):
    t0 = time.time()
    print(f"\n>>> Starting {desc}: {len(tasks)} runs (pool={pool_size})...", flush=True)
    results = []
    with mp.Pool(processes=pool_size) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker_sim_task, tasks), 1):
            results.append(res)
            if i % max(1, len(tasks) // 8) == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"    [{i}/{len(tasks)}] {res['dataset']} | {res['model']} (seed={res['seed']}) "
                      f"Val={res['final_val']/1e6:.2f}M Err={res['mean_esterr']:.3f} ({el:.1f}s)", flush=True)
    print(f"<<< Finished {desc} in {time.time()-t0:.1f}s", flush=True)
    return results


def run_stage1():
    """Stage 1: Full Table 3 + Fig 5 (Overall) + Fig 8 (Stability) + Fig 12 (Ablation 10-run)."""
    tasks = []
    T, N, k = 5000, 2000, 20

    # NYC: 10 runs for core POETIC/Oracle/Ablation models, 5 runs for other baselines
    nyc_10 = ['Oracle', 'POETIC', 'POETIC (Clean)', 'w/o StabRep', 'w/o Phi', 'w/o Both']
    nyc_5 = ['POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'PrivCO', 'Greedy', 'Random']
    for m in nyc_10:
        adv = 0.0 if m == 'POETIC (Clean)' else 0.30
        for ri in range(10):
            tasks.append(('s1', 'NYC', m, SEED + ri, T, N, k, adv, 'mixed3', None, None))
    for m in nyc_5:
        for ri in range(5):
            tasks.append(('s1', 'NYC', m, SEED + ri, T, N, k, 0.30, 'mixed3', None, None))
    # Clean baselines on NYC (5 runs)
    for m in ['Oracle', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'PrivCO', 'Greedy', 'Random', 'POETIC-slow']:
        for ri in range(5):
            tasks.append(('s1_clean', 'NYC', m, SEED + ri, T, N, k, 0.0, 'mixed3', None, None))

    # TDrive: 5 runs across all models (30% Adv + Clean)
    all_td = ['Oracle', 'POETIC', 'w/o StabRep', 'w/o Phi', 'w/o Both',
              'POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'PrivCO', 'Greedy', 'Random']
    for m in all_td:
        for ri in range(5):
            tasks.append(('s1', 'TDrive', m, SEED + ri, T, N, k, 0.30, 'mixed3', None, None))
    for m in ['Oracle', 'POETIC', 'POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'PrivCO', 'Greedy', 'Random']:
        for ri in range(5):
            tasks.append(('s1_clean', 'TDrive', m, SEED + ri, T, N, k, 0.0, 'mixed3', None, None))

    raw = run_parallel_tasks(tasks, "Stage 1 (Table 3, Fig 5, Fig 8, Fig 12)")

    grouped = {'NYC_30': {}, 'NYC_Clean': {}, 'TDrive_30': {}, 'TDrive_Clean': {}}
    for r in raw:
        if r['model'] == 'POETIC (Clean)':
            bucket = f"{r['dataset']}_Clean"
            mkey = 'POETIC'
        elif r['tag'] == 's1_clean':
            bucket = f"{r['dataset']}_Clean"
            mkey = r['model']
        else:
            bucket = f"{r['dataset']}_30"
            mkey = r['model']
        grouped[bucket].setdefault(mkey, []).append(r)

    summary = {b: {m: aggregate_runs(runs) for m, runs in d.items()} for b, d in grouped.items()}
    with open('results/vldb_stage1.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Saved results/vldb_stage1.json")


def run_stage2():
    """Stage 2: Fig 6 (Decoupling Effectiveness) + Fig 7 (Strategic/Adversarial Ratio Sweep)."""
    tasks = []
    T, N, k = 5000, 2000, 20
    ratios = [0.0, 0.10, 0.30, 0.50, 0.70]
    models = ['Oracle', 'POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'PrivCO', 'Greedy', 'Random']

    for r in ratios:
        for m in models:
            for ri in range(3):
                tasks.append(('s2_strat', 'NYC', m, SEED + ri, T, N, k, r, 'strategic', None, None))
                if r > 0.0 and m in ('POETIC', 'CW-C2UCB', 'Robust-CMAB', 'PrivCO', 'Truthful-DP-MAB', 'Greedy'):
                    tasks.append(('s2_adv', 'NYC', m, SEED + ri, T, N, k, r, 'pure_spoof', None, None))

    raw = run_parallel_tasks(tasks, "Stage 2 (Fig 6 Decoupling + Fig 7 Strategic Robustness)")
    grouped = {'strategic': {}, 'pure_spoof': {}}
    for res in raw:
        mode = 'strategic' if res['tag'] == 's2_strat' else 'pure_spoof'
        rkey = str(int(round(res['adv_ratio'] * 100)))
        grouped[mode].setdefault(rkey, {}).setdefault(res['model'], []).append(res)

    summary = {
        mode: {rkey: {m: aggregate_runs(runs) for m, runs in md.items()} for rkey, md in rd.items()}
        for mode, rd in grouped.items()
    }
    with open('results/vldb_stage2.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Saved results/vldb_stage2.json")


def run_reputation_sim():
    """Fig 9 (Reputation Dynamics against Honey-Pot Oscillatory Attackers under [0, 5.0] DP)."""
    T, N, K = 1000, 100, 10
    variants = {
        'POETIC': lambda cfg, ids: POEPlatform(cfg, ids, name='POETIC', use_stability_reputation=True, use_decoupled_learning=True),
        'w/o StabRep': lambda cfg, ids: POEPlatform(cfg, ids, name='w/o StabRep', use_stability_reputation=False, use_decoupled_learning=True),
        'EMA-Only': lambda cfg, ids: POEPlatform(cfg, ids, name='EMA-Only', use_stability_reputation=False, use_decoupled_learning=False),
        'Instant': lambda cfg, ids: POEPlatform(cfg, ids, name='Instant', use_stability_reputation=True, use_decoupled_learning=True),
    }
    out = {v: {'stable_rep': np.zeros(T), 'manip_rep': np.zeros(T), 'gap': np.zeros(T), 'selections': []} for v in variants}
    num_runs = 5
    for ri in range(num_runs):
        for vname, fn in variants.items():
            random.seed(SEED + ri)
            np.random.seed(SEED + ri)
            cfg = Config()
            cfg.TOTAL_ROUNDS = T
            cfg.DEFAULT_NUM_WORKERS = N
            cfg.DEFAULT_NUM_WINNERS = K
            cfg.MAX_PARTICIPATION_CAP = None  # Disable lifetime cap here so T=1000 trajectory displays full evolution
            cfg.EXPLORATION_EPSILON = 0.02
            if vname == 'Instant':
                cfg.REPUTATION_LEARNING_RATE = 0.85
                cfg.VARIANCE_LEARNING_RATE = 0.85

            ids = list(range(N))
            plat = fn(cfg, ids)
            workers = {wid: Worker(wid, cfg) for wid in ids}
            stable_id, manip_id = 0, 1
            workers[manip_id].set_strategy('oscillatory')
            sel_cnt = 0

            for t in range(T):
                for wid, w in workers.items():
                    if wid == stable_id:
                        w.force_utility, w.force_cost = 420.0, 35.0
                    elif wid == manip_id:
                        # Honey-pot oscillatory attacker: 15 rounds high quality + low bid, 15 rounds low quality + high bid
                        if (t // 15) % 2 == 0:
                            w.force_utility, w.force_cost = 460.0, 20.0
                        else:
                            w.force_utility, w.force_cost = 40.0, 85.0
                    elif 2 <= wid <= 20:
                        w.force_utility, w.force_cost = 415.0 + (wid % 3) * 5.0, 35.0
                    else:
                        w.force_utility, w.force_cost = 220.0, 55.0
                    w.update_state_for_round(None, None, t)

                winners, _ = plat.run_round(t, ids, workers, None, dp_epsilon=5.0, num_winners=K)
                sr = plat.worker_reputations[stable_id]
                mr = plat.worker_reputations[manip_id]
                out[vname]['stable_rep'][t] += sr / num_runs
                out[vname]['manip_rep'][t] += mr / num_runs
                out[vname]['gap'][t] += (sr - mr) / num_runs
                if manip_id in winners:
                    sel_cnt += 1
            out[vname]['selections'].append(sel_cnt)

    rep_summary = {}
    for vname, d in out.items():
        rep_summary[vname] = {
            'stable_rep': d['stable_rep'].tolist(),
            'manip_rep': d['manip_rep'].tolist(),
            'gap': d['gap'].tolist(),
            'selections_mean': float(np.mean(d['selections'])),
            'selections_std': float(np.std(d['selections'])),
        }
    return rep_summary


def run_stage3():
    """Stage 3: Fig 9 (Reputation) + Fig 10 (Contamination Grid) + Fig 11 (Privacy Tradeoff)."""
    print("\n>>> Running Fig 9 (Reputation Dynamics)...", flush=True)
    rep_summary = run_reputation_sim()

    # Fig 10: Contamination Grid on NYC (T=5000, N=1000, 3 runs)
    grid_tasks = []
    ratios = [0.0, 0.20, 0.50]
    eps_grid = [0.2, 0.5, 1.0, 2.0, 5.0, float('inf')]
    for r in ratios:
        for eps in eps_grid:
            for m in ['Oracle', 'POETIC', 'w/o Phi']:
                if m == 'Oracle' and eps != eps_grid[0]:
                    continue
                for ri in range(3):
                    grid_tasks.append(('s3_grid', 'NYC', m, SEED + ri, 5000, 1000, 20, r, 'mixed3', eps, None))
    raw_grid = run_parallel_tasks(grid_tasks, "Stage 3a (Fig 10 Contamination Grid)")

    # Fig 11: Privacy Tradeoff on NYC & TDrive (T=5000, N=2000, 3 runs)
    priv_tasks = []
    eps_priv = [0.2, 0.5, 1.0, 2.0, 5.0, float('inf')]
    priv_models = ['POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Truthful-DP-MAB', 'PrivCO']
    for ds in ['NYC', 'TDrive']:
        for eps in eps_priv:
            for m in priv_models:
                if m == 'PrivCO' and eps != eps_priv[0]:
                    continue
                for ri in range(3):
                    priv_tasks.append(('s3_priv', ds, m, SEED + ri, 5000, 2000, 20, 0.30, 'mixed3', eps, None))
        for ri in range(3):
            priv_tasks.append(('s3_priv_opt', ds, 'Oracle', SEED + ri, 5000, 2000, 20, 0.30, 'mixed3', None, None))

    raw_priv = run_parallel_tasks(priv_tasks, "Stage 3b (Fig 11 Privacy Tradeoff NYC + TDrive)")

    grid_grp = {}
    for res in raw_grid:
        rkey = f"r={int(round(res['adv_ratio']*100))}_e={res['dp_epsilon']}"
        grid_grp.setdefault(rkey, {}).setdefault(res['model'], []).append(res)

    priv_grp = {'NYC': {}, 'TDrive': {}}
    for res in raw_priv:
        ds = res['dataset']
        ekey = str(res['dp_epsilon'])
        priv_grp[ds].setdefault(ekey, {}).setdefault(res['model'], []).append(res)

    summary = {
        'reputation': rep_summary,
        'contamination_grid': {k: {m: aggregate_runs(runs) for m, runs in md.items()} for k, md in grid_grp.items()},
        'privacy_tradeoff': {
            ds: {ekey: {m: aggregate_runs(runs) for m, runs in md.items()} for ekey, md in ed.items()}
            for ds, ed in priv_grp.items()
        }
    }
    with open('results/vldb_stage3.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Saved results/vldb_stage3.json")


def run_stage4():
    """Stage 4: Fig 13 (Efficiency vs N, k) + Fig 14 (Hyperparameter Sensitivity g, lambda, alpha, beta)."""
    # Fig 13: Efficiency (300 rounds per setting, 3 runs each on NYC and TDrive)
    eff_tasks = []
    for ds in ['NYC', 'TDrive']:
        for N_val in [500, 1000, 2000, 3000, 5000]:
            for m in ['POETIC', 'POETIC-slow', 'PrivCO']:
                for ri in range(3):
                    eff_tasks.append(('s4_eff_N', ds, m, SEED + ri, 200, N_val, 20, 0.30, 'mixed3', None, None))
        for k_val in [10, 20, 40, 60, 80, 100]:
            for m in ['POETIC', 'POETIC-slow', 'PrivCO']:
                for ri in range(3):
                    c_val = max(10, math.ceil(k_val / 2))
                    ov = {'WINNERS_PER_GROUP': c_val}
                    eff_tasks.append(('s4_eff_k', ds, m, SEED + ri, 200, 2000, k_val, 0.30, 'mixed3', None, ov))
    raw_eff = run_parallel_tasks(eff_tasks, "Stage 4a (Fig 13 Efficiency)")

    # Fig 14: Hyperparameter Sensitivity on NYC (T=5000, N=2000, 3 runs each)
    sens_tasks = []
    sweeps = {
        'g': [('DEFAULT_GROUP_SIZE', g, {'DEFAULT_GROUP_SIZE': g, 'WINNERS_PER_GROUP': max(2, g // 5)}) for g in [10, 20, 50, 100]],
        'lambda': [('STABILITY_PENALTY_LAMBDA', lv, {'STABILITY_PENALTY_LAMBDA': lv}) for lv in [0.0, 0.5, 1.0, 2.0, 3.0]],
        'beta': [('REPUTATION_BONUS_FACTOR', bv, {'REPUTATION_BONUS_FACTOR': bv}) for bv in [0.0, 0.4, 0.8, 1.2, 1.6]],
        'p_audit': [('AUDIT_PROB', pv, {'AUDIT_PROB': pv}) for pv in [0.2, 0.4, 0.6, 0.8, 1.0]],
    }
    for pname, items in sweeps.items():
        for _, pval, ov in items:
            for ri in range(3):
                sens_tasks.append((f's4_sens_{pname}_{pval}', 'NYC', 'POETIC', SEED + ri, 5000, 2000, 20, 0.30, 'mixed3', None, ov))
    raw_sens = run_parallel_tasks(sens_tasks, "Stage 4b (Fig 14 Hyperparameter Sensitivity)")

    eff_grp = {'NYC': {'N': {}, 'k': {}}, 'TDrive': {'N': {}, 'k': {}}}
    for res in raw_eff:
        ds = res['dataset']
        axis = 'N' if res['tag'] == 's4_eff_N' else 'k'
        x_val = str(res['N'] if axis == 'N' else res['k'])
        eff_grp[ds][axis].setdefault(x_val, {}).setdefault(res['model'], []).append(res)

    sens_grp = {}
    for res in raw_sens:
        # tag format: s4_sens_{pname}_{pval}
        parts = res['tag'].split('_')
        pval = parts[-1]
        pname = '_'.join(parts[2:-1])
        sens_grp.setdefault(pname, {}).setdefault(pval, []).append(res)

    summary = {
        'efficiency': {
            ds: {
                axis: {x_val: {m: aggregate_runs(runs) for m, runs in md.items()} for x_val, md in ad.items()}
                for axis, ad in dd.items()
            }
            for ds, dd in eff_grp.items()
        },
        'sensitivity': {
            pname: {pval: aggregate_runs(runs) for pval, runs in pd.items()}
            for pname, pd in sens_grp.items()
        }
    }
    with open('results/vldb_stage4.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Saved results/vldb_stage4.json")


def run_quick_smoke():
    """Fast single-seed sanity verification across NYC Taxi (T=200, N=200, k=10)."""
    models = ['Oracle', 'POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB']
    out = {}
    for m in models:
        res = _worker_sim_task(('quick', 'NYC', m, SEED, 200, 200, 10, 0.30, 'mixed3', 1.0, None))
        out[m] = {
            'final_val': res['final_val'],
            'mean_esterr': res['mean_esterr'],
            'mean_dep': res['mean_dep'],
        }
        print(f"  [Quick] {m:12s} | CumNSV={res['final_val']:8.1f} | EstErr={res['mean_esterr']:.3f} | D_direct={res['mean_dep']:.4f}")
    with open('results/vldb_quick_smoke.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print("Saved results/vldb_quick_smoke.json")


def main():
    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.quick:
        run_quick_smoke()
        return
    if args.all or args.stage == 1:
        run_stage1()
    if args.all or args.stage == 2:
        run_stage2()
    if args.all or args.stage == 3:
        run_stage3()
    if args.all or args.stage == 4:
        run_stage4()


if __name__ == '__main__':
    main()
