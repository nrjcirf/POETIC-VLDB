# plot_vldb_all_figures.py
"""
Unified Publication Figure Generator for POETIC (VLDB 2027)
============================================================
Reads strictly from real simulation outputs:
  - results/vldb_stage1.json
  - results/vldb_stage2.json
  - results/vldb_stage3.json
  - results/vldb_stage4.json

Generates all 9 empirical figures into d:/src/VLDB/figures/ (and prints Table 3 stats):
  - fig1_overall_comparison.pdf       (Paper Fig. 5)
  - fig_decoupling_effectiveness.pdf  (Paper Fig. 6)
  - fig2_strategic_robustness.pdf     (Paper Fig. 7)
  - fig4_stability.pdf                (Paper Fig. 8)
  - fig5_reputation_real.pdf          (Paper Fig. 9)
  - fig3_contamination.pdf            (Paper Fig. 10)
  - fig6_privacy_tradeoff_icde.pdf    (Paper Fig. 11)
  - fig7_mechanism_ablation.pdf       (Paper Fig. 12)
  - fig_efficiency_icde.pdf           (Paper Fig. 13)
  - fig_sensitivity_analysis.pdf      (Paper Fig. 14 - VLDB Hyperparameter Sensitivity)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.titlesize': 12.5,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9.0,
    'figure.dpi': 300,
    'pdf.fonttype': 42,
    'lines.linewidth': 2.0,
    'axes.grid': True,
    'grid.linestyle': ':',
    'grid.alpha': 0.55,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

OUT_DIR = os.environ.get('POETIC_FIG_DIR', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

STYLES = {
    'POETIC':          {'color': '#003366', 'ls': '-',  'marker': 'o', 'label': 'POETIC (Ours)', 'lw': 2.5, 'zorder': 8},
    'POETIC (Full)':   {'color': '#003366', 'ls': '-',  'marker': 'o', 'label': 'POETIC (Full)', 'lw': 2.5, 'zorder': 8},
    'POETIC-slow':     {'color': '#0055A4', 'ls': '--', 'marker': 's', 'label': 'POETIC-slow',   'lw': 2.0, 'zorder': 7},
    'Oracle':          {'color': '#000000', 'ls': '--', 'marker': '',  'label': 'Oracle (Opt)',  'lw': 2.2, 'zorder': 6},
    'w/o StabRep':     {'color': '#d35400', 'ls': '-.', 'marker': '^', 'label': 'w/o StabRep',   'lw': 2.1, 'zorder': 6},
    'w/o Phi':         {'color': '#c0392b', 'ls': '--', 'marker': 's', 'label': r'w/o $\Phi$',   'lw': 2.1, 'zorder': 6},
    'w/o Both':        {'color': '#7f8c8d', 'ls': ':',  'marker': 'v', 'label': 'w/o Both',      'lw': 2.0, 'zorder': 5},
    'Truthful-DP-MAB': {'color': '#8e44ad', 'ls': ':',  'marker': 'v', 'label': 'Truthful-DP-MAB', 'lw': 2.0, 'zorder': 5},
    'CW-C2UCB':        {'color': '#8c564b', 'ls': '-.', 'marker': 'D', 'label': 'CW-C2UCB',        'lw': 2.0, 'zorder': 5},
    'Robust-CMAB':     {'color': '#e67e22', 'ls': '-.', 'marker': 'P', 'label': 'Robust-CMAB',     'lw': 2.1, 'zorder': 5},
    'OPPS-adapted':    {'color': '#27ae60', 'ls': '-.', 'marker': '^', 'label': 'OPPS-adapted',  'lw': 2.0, 'zorder': 4},
    'PrivCO':          {'color': '#c0392b', 'ls': '-.', 'marker': 'x', 'label': 'PrivCO',        'lw': 2.0, 'zorder': 4},
    'Greedy':          {'color': '#16a085', 'ls': '--', 'marker': 'd', 'label': 'Greedy',        'lw': 1.9, 'zorder': 3},
    'Random':          {'color': '#7f8c8d', 'ls': ':',  'marker': 'p', 'label': 'Random',        'lw': 1.9, 'zorder': 2},
}

ROUNDS = np.array([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000])


def load_json(path):
    if not os.path.exists(path):
        print(f"[SKIP] Missing {path}")
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_stage1_figures(s1):
    # Print formatted Table 3 verification summary
    print("\n" + "="*95)
    print("  TABLE 3 EXACT NUMBERS FROM vldb_stage1.json")
    print("="*95)
    for bucket in ['NYC_30', 'NYC_Clean', 'TDrive_30', 'TDrive_Clean']:
        print(f"\n--- {bucket} ---")
        opt_val = s1[bucket]['Oracle']['final_val_mean']
        for m, d in s1[bucket].items():
            val = d['final_val_mean'] / 1e6
            val_s = d['final_val_std'] / 1e6
            reg = (opt_val - d['final_val_mean']) / 1e6
            ee = d['mean_esterr_mean']
            ee_s = d['mean_esterr_std']
            rt = d['mean_rt_ms_mean']
            cc = d['mean_comm_mb_mean']
            rv = d['mean_rvar_mean'] / 1e6
            mt = d['max_t_mean']
            mp = d['manip_total_mean']
            print(f"  {m:16s} | Val={val:6.2f}+/-{val_s:4.2f}M | Reg={reg:6.2f}M | "
                  f"Err={ee:5.3f}+/-{ee_s:4.3f} | Var={rv:6.2f}M | RT={rt:8.1f}ms | Comm={cc:5.2f}MB | "
                  f"MaxT={mt:4.1f} | Manip={mp:7.0f}")

    # ── Fig. 5: fig1_overall_comparison.pdf (2 x 4) ────────────────────────
    fig, axs = plt.subplots(2, 4, figsize=(22, 9.5))
    models_util = ['Oracle', 'POETIC', 'POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Random', 'Truthful-DP-MAB', 'PrivCO', 'Greedy']
    models_reg = ['POETIC', 'POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Random', 'Truthful-DP-MAB', 'PrivCO', 'Greedy']
    models_err = ['POETIC', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Truthful-DP-MAB', 'Greedy']

    panels_top = [
        ('NYC_30', '(a) NYC (30% Adv.): Utility'),
        ('NYC_Clean', '(b) NYC (Clean): Utility'),
        ('TDrive_30', '(c) T-Drive (30% Adv.): Utility'),
        ('TDrive_Clean', '(d) T-Drive (Clean): Utility'),
    ]
    for col, (bkey, title) in enumerate(panels_top):
        ax = axs[0, col]
        for m in models_util:
            if m not in s1[bkey]:
                continue
            st = STYLES[m]
            y = np.array(s1[bkey][m]['cp_vals_mean']) / 1e6
            ys = np.array(s1[bkey][m]['cp_vals_std']) / 1e6
            ax.plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                    label=st['label'], lw=st['lw'], markersize=5.5, markevery=1, zorder=st['zorder'])
            ax.fill_between(ROUNDS, y - ys, y + ys, color=st['color'], alpha=0.10)
        ax.axvline(2500, color='gray', ls=':', alpha=0.7)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Interaction Round $t$')
        ax.set_ylabel(r'Cumulative Utility ($\times 10^6$)')
        if col == 0:
            ax.legend(loc='upper left', fontsize=8.0, frameon=True, ncol=1)

    panels_bot = [
        ('NYC_30', 'regret', '(e) NYC (30% Adv.): Regret'),
        ('NYC_Clean', 'regret', '(f) NYC (Clean): Regret'),
        ('NYC_30', 'err', '(g) NYC (30% Adv.): EstErr'),
        ('NYC_Clean', 'err', '(h) NYC (Clean): EstErr'),
    ]
    for col, (bkey, metric, title) in enumerate(panels_bot):
        ax = axs[1, col]
        if metric == 'regret':
            opt_arr = np.array(s1[bkey]['Oracle']['cp_vals_mean']) / 1e6
            for m in models_reg:
                if m not in s1[bkey]:
                    continue
                st = STYLES[m]
                y = opt_arr - np.array(s1[bkey][m]['cp_vals_mean']) / 1e6
                ys = np.array(s1[bkey][m]['cp_vals_std']) / 1e6
                ax.plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                        label=st['label'], lw=st['lw'], markersize=5.5, zorder=st['zorder'])
                ax.fill_between(ROUNDS, y - ys, y + ys, color=st['color'], alpha=0.08)
            ax.set_ylabel(r'Cumulative Regret ($\times 10^6$)')
            if col == 0:
                ax.legend(loc='upper left', fontsize=8.0, frameon=True)
        else:
            for m in models_err:
                if m not in s1[bkey]:
                    continue
                st = STYLES[m]
                y = np.array(s1[bkey][m]['cp_errs_mean'])
                ys = np.array(s1[bkey][m]['cp_errs_std'])
                ax.plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                        label=st['label'], lw=st['lw'], markersize=5.5, zorder=st['zorder'])
                ax.fill_between(ROUNDS, y - ys, y + ys, color=st['color'], alpha=0.10)
            ax.set_ylabel(r'Mean EstErr $|W_i - q_i|$')
            ax.set_ylim(0.0, 4.5)
            if col == 2:
                ax.legend(loc='upper left', fontsize=8.0, frameon=True)
        ax.axvline(2500, color='gray', ls=':', alpha=0.7)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Interaction Round $t$')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig1_overall_comparison.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig1_overall_comparison.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig1_overall_comparison.pdf")

    # ── Fig. 8: fig4_stability.pdf (1 x 3) ─────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    bkey = 'NYC_30'
    opt_arr = np.array(s1[bkey]['Oracle']['cp_vals_mean']) / 1e6

    for m in models_util:
        if m not in s1[bkey]:
            continue
        st = STYLES[m]
        y = np.array(s1[bkey][m]['cp_vals_mean']) / 1e6
        axes[0].plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markevery=2)
    axes[0].set_title('(a) Utility Convergence (NYC, 30% Adv.)', fontweight='bold')
    axes[0].set_xlabel('Round $t$')
    axes[0].set_ylabel(r'Cumulative Utility ($\times 10^6$)')
    axes[0].axvline(2500, color='gray', ls=':', alpha=0.7)
    axes[0].text(2570, 175, 'Concept Drift', fontsize=9, color='gray', style='italic')
    axes[0].legend(loc='upper left', fontsize=8.0, frameon=True)

    for m in models_reg:
        if m not in s1[bkey]:
            continue
        st = STYLES[m]
        reg = opt_arr - np.array(s1[bkey][m]['cp_vals_mean']) / 1e6
        axes[1].plot(ROUNDS, reg, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markevery=2)
    axes[1].set_title('(b) Dynamic Tracking Regret', fontweight='bold')
    axes[1].set_xlabel('Round $t$')
    axes[1].set_ylabel(r'Cumulative Regret ($\times 10^6$)')
    axes[1].axvline(2500, color='gray', ls=':', alpha=0.7)

    for m in models_util:
        if m not in s1[bkey]:
            continue
        st = STYLES[m]
        cv_arr = np.array(s1[bkey][m]['cp_vals_mean'])
        diffs = np.diff(np.insert(cv_arr, 0, 0.0)) / 500.0
        rv = np.array(s1[bkey][m]['cp_rvars_mean']) / (diffs ** 2 + 1e-9)
        axes[2].plot(ROUNDS, rv, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markevery=2)
    axes[2].set_title(r'(c) Normalized Volatility ($\mathrm{CV}^2$, $W=50$)', fontweight='bold')
    axes[2].set_xlabel('Round $t$')
    axes[2].set_ylabel(r'Normalized Rolling Volatility ($\mathrm{Var}/\mu^2$)')
    axes[2].axvline(2500, color='gray', ls=':', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig4_stability.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig4_stability.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig4_stability.pdf")

    # ── Fig. 12: fig7_mechanism_ablation.pdf (1 x 3, 10 runs +/- std) ──────
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    abl_models = [('POETIC', 'POETIC (Full)'), ('w/o StabRep', 'w/o StabRep'),
                  ('w/o Phi', 'w/o Phi'), ('w/o Both', 'w/o Both')]

    for mkey, style_key in abl_models:
        st = STYLES[style_key]
        y = np.array(s1['NYC_30'][mkey]['cp_vals_mean']) / 1e6
        ys = np.array(s1['NYC_30'][mkey]['cp_vals_std']) / 1e6
        axes[0].plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markevery=2)
        axes[0].fill_between(ROUNDS, y - ys, y + ys, color=st['color'], alpha=0.14)
    axes[0].set_title('(a) Cumulative Utility ($10^6$)', fontweight='bold')
    axes[0].set_xlabel('Round $t$')
    axes[0].set_ylabel(r'Cumulative Utility ($\times 10^6$)')
    axes[0].axvline(2500, color='gray', ls=':', alpha=0.7)
    axes[0].text(2560, 15, 'Concept Drift', fontsize=9, color='gray', style='italic')
    axes[0].legend(loc='upper left', frameon=True)

    for mkey, style_key in abl_models:
        st = STYLES[style_key]
        y = np.array(s1['NYC_30'][mkey]['cp_errs_mean'])
        ys = np.array(s1['NYC_30'][mkey]['cp_errs_std'])
        axes[1].plot(ROUNDS, y, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markevery=2)
        axes[1].fill_between(ROUNDS, y - ys, y + ys, color=st['color'], alpha=0.14)
    axes[1].set_title('(b) Winner Quality Estimation Error', fontweight='bold')
    axes[1].set_xlabel('Round $t$')
    axes[1].set_ylabel(r'Mean Estimation Error $|W_i - q_i|$')
    axes[1].axvline(2500, color='gray', ls=':', alpha=0.7)
    axes[1].legend(loc='upper left', frameon=True)

    bar_labels = ['POETIC', 'w/o StabRep', r'w/o $\Phi$', 'w/o Both']
    manip_means = [s1['NYC_30'][m]['manip_total_mean'] / 1000.0 for m, _ in abl_models]
    manip_stds = [s1['NYC_30'][m]['manip_total_std'] / 1000.0 for m, _ in abl_models]
    colors = [STYLES[sk]['color'] for _, sk in abl_models]
    bars = axes[2].bar(bar_labels, manip_means, yerr=manip_stds, capsize=4,
                       color=colors, width=0.52, edgecolor='black', lw=1.2, alpha=0.9)
    axes[2].set_title(r'(c) Adversary Selections ($\times 10^3$)', fontweight='bold')
    axes[2].set_ylabel(r'Cumulative Manipulator Selections ($\times 10^3$)')
    axes[2].tick_params(axis='x', rotation=12)
    for b, v, vs in zip(bars, manip_means, manip_stds):
        axes[2].text(b.get_x() + b.get_width() / 2, v + vs + 1.8, f"{v:.1f}k",
                     ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[2].set_ylim(0, max(m + s for m, s in zip(manip_means, manip_stds)) * 1.15)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig7_mechanism_ablation.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig7_mechanism_ablation.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig7_mechanism_ablation.pdf")


def plot_stage2_figures(s2):
    # ── Fig. 6: fig_decoupling_effectiveness.pdf (1 x 2) ───────────────────
    strat = s2['strategic']
    ratios_s = sorted(strat.keys(), key=int)
    ratios_f = [int(r) / 100.0 for r in ratios_s]

    print("\n=== STAGE 2 STRATEGIC (D_t, Val, Err) ===")
    for rk in ratios_s:
        print(f"  r={rk}%: " + ", ".join(
            f"{m}:(D={strat[rk][m]['mean_dep_mean']:.4f}, V={strat[rk][m]['final_val_mean']/1e6:.2f}M, E={strat[rk][m]['mean_esterr_mean']:.2f})"
            for m in ['POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'Truthful-DP-MAB', 'OPPS-adapted', 'Greedy']
            if m in strat[rk]
        ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    models_dec = ['POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Truthful-DP-MAB', 'Greedy']
    for m in models_dec:
        if m not in strat[ratios_s[0]]:
            continue
        st = STYLES[m]
        deps = [strat[r][m]['mean_dep_mean'] for r in ratios_s]
        ax1.plot(ratios_f, deps, color=st['color'], ls=st['ls'], marker=st['marker'],
                 label=st['label'], lw=st['lw'], markersize=6)
    ax1.set_title(r'(a) Direct Coupling $\mathcal{D}_t^{\text{direct}}$ vs. Ratio', fontweight='bold')
    ax1.set_xlabel('Strategic Worker Ratio ($r$)')
    ax1.set_ylabel(r'Counterfactual Sensitivity $\mathcal{D}_t^{\text{direct}}$')
    ax1.legend(loc='upper left', fontsize=8.0, frameon=True)

    for m in ['POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Truthful-DP-MAB', 'Greedy']:
        if m not in strat[ratios_s[0]]:
            continue
        st = STYLES[m]
        errs = [strat[r][m]['mean_esterr_mean'] for r in ratios_s]
        ax2.plot(ratios_f, errs, color=st['color'], ls=st['ls'], marker=st['marker'],
                 label=st['label'], lw=st['lw'], markersize=6)
    ax2.set_title('(b) Quality Estimation Error vs. Manipulation Ratio', fontweight='bold')
    ax2.set_xlabel('Strategic Worker Ratio ($r$)')
    ax2.set_ylabel(r'Mean Estimation Error $|W_i - q_i|$')
    ax2.legend(loc='upper left', fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_decoupling_effectiveness.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig_decoupling_effectiveness.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig_decoupling_effectiveness.pdf")

    # ── Fig. 7: fig2_strategic_robustness.pdf (1 x 2) ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    r_pct = [int(r) for r in ratios_s]

    for m in ['POETIC', 'POETIC-slow', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Random', 'Truthful-DP-MAB', 'PrivCO', 'Greedy']:
        if m not in strat[ratios_s[0]]:
            continue
        st = STYLES[m]
        vals = [strat[r][m]['final_val_mean'] / 1e6 for r in ratios_s]
        stds = [strat[r][m]['final_val_std'] / 1e6 for r in ratios_s]
        axes[0].plot(r_pct, vals, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markersize=6)
        axes[0].fill_between(r_pct, np.array(vals)-np.array(stds), np.array(vals)+np.array(stds),
                             color=st['color'], alpha=0.10)
    axes[0].set_title('(a) Mixed Strategic Contamination', fontweight='bold')
    axes[0].set_xlabel('Strategic Worker Ratio (%)')
    axes[0].set_ylabel(r'Cumulative Utility ($\times 10^6$)')
    axes[0].set_xticks(r_pct)
    axes[0].legend(loc='best', fontsize=8.0, frameon=True)

    pure = s2['pure_spoof']
    for m in ['POETIC', 'CW-C2UCB', 'Robust-CMAB', 'Random', 'Truthful-DP-MAB', 'PrivCO', 'Greedy']:
        if m not in strat[ratios_s[0]]:
            continue
        st = STYLES[m]
        vals = []
        for r in ratios_s:
            if r == '0' or m == 'Random' or m not in pure.get(r, {}):
                vals.append(strat[r][m]['final_val_mean'] / 1e6)
            else:
                vals.append(pure[r][m]['final_val_mean'] / 1e6)
        axes[1].plot(r_pct, vals, color=st['color'], ls=st['ls'], marker=st['marker'],
                     label=st['label'], lw=st['lw'], markersize=6)
    axes[1].set_title('(b) Oscillatory & Decay Spoofing', fontweight='bold')
    axes[1].set_xlabel('Adversarial Worker Ratio (%)')
    axes[1].set_ylabel(r'Cumulative Utility ($\times 10^6$)')
    axes[1].set_xticks(r_pct)
    axes[1].legend(loc='best', fontsize=8.0, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig2_strategic_robustness.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig2_strategic_robustness.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig2_strategic_robustness.pdf")


def plot_stage3_figures(s3):
    # ── Fig. 9: fig5_reputation_real.pdf (1 x 4) ───────────────────────────
    rep = s3['reputation']
    T = len(rep['POETIC']['stable_rep'])
    x_t = np.arange(T)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    rep_styles = {
        'POETIC':      {'color': '#003366', 'ls': '-',  'lw': 2.2},
        'w/o StabRep': {'color': '#d35400', 'ls': '--', 'lw': 1.9},
        'EMA-Only':    {'color': '#2ca02c', 'ls': '-.', 'lw': 1.9},
        'Instant':     {'color': '#9467bd', 'ls': ':',  'lw': 1.8},
    }
    for m, d in rep.items():
        st = rep_styles[m]
        axes[0].plot(x_t, d['stable_rep'], label=m, **st)
        axes[1].plot(x_t, d['manip_rep'], label=m, **st)
        axes[3].plot(x_t, d['gap'], label=m, **st)
    axes[0].set_title('(a) Stable Worker Reputation', fontweight='bold')
    axes[0].set_ylabel('Reputation Score $R_i(t)$')
    axes[0].set_xlabel('Round $t$')
    axes[0].legend(loc='lower right', fontsize=8.5, frameon=True)

    axes[1].set_title('(b) Oscillatory Attacker Reputation', fontweight='bold')
    axes[1].set_ylabel('Reputation Score $R_i(t)$')
    axes[1].set_xlabel('Round $t$')

    methods = list(rep.keys())
    sels = [rep[m]['selections_mean'] for m in methods]
    sels_std = [rep[m]['selections_std'] for m in methods]
    bars = axes[2].bar(methods, sels, yerr=sels_std, capsize=4,
                       color=[rep_styles[m]['color'] for m in methods],
                       edgecolor='black', lw=1.2, alpha=0.9)
    axes[2].set_title('(c) Manipulator Selections', fontweight='bold')
    axes[2].set_ylabel('Times Selected (out of 1000)')
    axes[2].tick_params(axis='x', rotation=15)
    for b, v, s in zip(bars, sels, sels_std):
        axes[2].text(b.get_x() + b.get_width() / 2, v + s + 18, f"{v:.0f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[2].set_ylim(0, max(v + s for v, s in zip(sels, sels_std)) * 1.15)

    axes[3].set_title('(d) Reputation Separation Gap', fontweight='bold')
    axes[3].set_ylabel('Gap (Stable $-$ Manipulative)')
    axes[3].set_xlabel('Round $t$')
    axes[3].axhline(0, color='black', lw=1.2, alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig5_reputation_real.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig5_reputation_real.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig5_reputation_real.pdf")

    # ── Fig. 10: fig3_contamination.pdf (1 x 4) ────────────────────────────
    grid = s3['contamination_grid']
    ratios = sorted(set(int(k.split('_')[0].split('=')[1]) for k in grid.keys()))
    eps_strs = sorted(set(k.split('_')[1].split('=')[1] for k in grid.keys()),
                      key=lambda x: float('inf') if x == 'inf' else float(x))
    eps_disp = [r'$\infty$' if e == 'inf' else e for e in eps_strs]

    hm_err = np.zeros((len(ratios), len(eps_strs)))
    hm_reg = np.zeros((len(ratios), len(eps_strs)))
    for i, r in enumerate(ratios):
        opt_val = grid[f"r={r}_e={eps_strs[0]}"]['Oracle']['final_val_mean']
        for j, e in enumerate(eps_strs):
            d = grid[f"r={r}_e={e}"]['POETIC']
            hm_err[i, j] = d['mean_esterr_mean']
            hm_reg[i, j] = (opt_val - d['final_val_mean']) / 1e6

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    sns.heatmap(hm_err, annot=True, fmt='.2f', cmap='YlOrRd', xticklabels=eps_disp,
                yticklabels=[f"{r}%" for r in ratios], cbar_kws={'label': 'EstErr'}, ax=axes[0])
    axes[0].set_title('(a) POETIC EstErr Heatmap', fontweight='bold')
    axes[0].set_xlabel(r'Single-Round $\epsilon_{\text{step}}$')
    axes[0].set_ylabel('Adversarial Ratio')

    sns.heatmap(hm_reg, annot=True, fmt='.1f', cmap='YlGnBu', xticklabels=eps_disp,
                yticklabels=[f"{r}%" for r in ratios], cbar_kws={'label': r'Regret ($10^6$)'}, ax=axes[1])
    axes[1].set_title('(b) POETIC Regret Heatmap', fontweight='bold')
    axes[1].set_xlabel(r'Single-Round $\epsilon_{\text{step}}$')
    axes[1].set_ylabel('Adversarial Ratio')

    r_lss = ['-', '--', ':']
    x_idx = np.arange(len(eps_strs))
    for m, col, mk in [('POETIC', '#003366', 'o'), ('w/o Phi', '#c0392b', 's')]:
        for idx, r in enumerate(ratios):
            errs = [grid[f"r={r}_e={e}"][m]['mean_esterr_mean'] for e in eps_strs]
            utils = [grid[f"r={r}_e={e}"][m]['final_val_mean'] / 1e6 for e in eps_strs]
            lbl = f"{'POETIC' if m=='POETIC' else r'w/o $\Phi$'} (r={r}%)"
            axes[2].plot(x_idx, errs, color=col, marker=mk, ls=r_lss[idx], label=lbl)
            axes[3].plot(x_idx, utils, color=col, marker=mk, ls=r_lss[idx], label=lbl)

    axes[2].set_title(r'(c) Estimation Error vs. $\epsilon_{\text{step}}$', fontweight='bold')
    axes[2].set_xticks(x_idx); axes[2].set_xticklabels(eps_disp)
    axes[2].set_xlabel(r'Privacy Budget $\epsilon_{\text{step}}$')
    axes[2].set_ylabel(r'Mean EstErr $|W_i - q_i|$')
    axes[2].legend(loc='best', fontsize=7.5, frameon=True)

    axes[3].set_title(r'(d) Cumulative Utility vs. $\epsilon_{\text{step}}$', fontweight='bold')
    axes[3].set_xticks(x_idx); axes[3].set_xticklabels(eps_disp)
    axes[3].set_xlabel(r'Privacy Budget $\epsilon_{\text{step}}$')
    axes[3].set_ylabel(r'Cumulative Utility ($\times 10^6$)')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig3_contamination.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig3_contamination.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig3_contamination.pdf")

    # ── Fig. 11: fig6_privacy_tradeoff_icde.pdf (2 x 3) ────────────────────
    priv = s3['privacy_tradeoff']
    eps_p = ['0.2', '0.5', '1.0', '2.0', '5.0', 'inf']
    eps_p_disp = ['0.2', '0.5', '1.0', '2.0', '5.0', r'$\infty$']
    x_i = np.arange(len(eps_p))
    p_models = ['POETIC', 'w/o Phi', 'CW-C2UCB', 'Robust-CMAB', 'OPPS-adapted', 'Truthful-DP-MAB', 'PrivCO']

    print("\n=== STAGE 3b PRIVACY TRADEOFF (CW-C2UCB) ===")
    for ds in ['NYC', 'TDrive']:
        print(f"  {ds} CW-C2UCB: " + ", ".join(
            f"eps={e}:{priv[ds][e]['CW-C2UCB']['final_val_mean']/1e6:.2f}M"
            for e in eps_p if 'CW-C2UCB' in priv[ds][e]
        ))

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.8))
    for row, ds in enumerate(['NYC', 'TDrive']):
        ds_d = priv[ds]
        opt_v = ds_d['None']['Oracle']['final_val_mean'] / 1e6
        ax_u, ax_r, ax_t = axes[row, 0], axes[row, 1], axes[row, 2]
        for m in p_models:
            st = STYLES[m]
            if m == 'PrivCO':
                v0 = ds_d[eps_p[0]][m]['final_val_mean'] / 1e6
                vals = [v0] * len(eps_p)
            else:
                vals = [ds_d[e][m]['final_val_mean'] / 1e6 for e in eps_p]
            regs = [max(0.0, opt_v - v) for v in vals]
            v_inf = vals[-1]
            rets = [(v / v_inf) * 100.0 if v_inf > 0 else 0.0 for v in vals]
            ax_u.plot(x_i, vals, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            ax_r.plot(x_i, regs, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            ax_t.plot(x_i, rets, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])

        off = row * 3
        ds_lbl = 'NYC Taxi' if ds == 'NYC' else 'T-Drive'
        ax_u.set_title(rf"({chr(97+off)}) Utility vs. $\epsilon_{{\text{{step}}}}$ ({ds_lbl})", fontweight='bold')
        ax_u.set_ylabel(r'Cumulative Utility ($\times 10^6$)')
        ax_r.set_title(rf"({chr(98+off)}) Regret vs. $\epsilon_{{\text{{step}}}}$ ({ds_lbl})", fontweight='bold')
        ax_r.set_ylabel(r'Cumulative Regret ($\times 10^6$)')
        ax_t.set_title(rf"({chr(99+off)}) Retention (%) vs. Non-Private ({ds_lbl})", fontweight='bold')
        ax_t.set_ylabel('Utility Retention (%)')
        ax_t.axhline(100, color='gray', ls='--', alpha=0.5)
        ax_t.axvspan(2, 4, color='#2ca02c', alpha=0.08, zorder=0)
        for ax in (ax_u, ax_r, ax_t):
            ax.set_xticks(x_i); ax.set_xticklabels(eps_p_disp)
            ax.set_xlabel(r'Single-Round Privacy Budget $\epsilon_{\text{step}}$')
        if row == 0:
            ax_u.legend(loc='best', fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig6_privacy_tradeoff_icde.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig6_privacy_tradeoff_icde.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig6_privacy_tradeoff_icde.pdf")


def plot_stage4_figures(s4):
    # ── Fig. 13: fig_efficiency_icde.pdf (2 x 3: Real 2PC Prototype + Model) ─
    eff = s4['efficiency']
    real_2pc = load_json('results/vldb_2pc_real_bench.json')
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4))

    if real_2pc:
        ns_2pc = sorted(real_2pc['N_sweep'].keys(), key=int)
        ks_2pc = sorted(real_2pc['k_sweep'].keys(), key=int)
        xs_n2 = [int(x) for x in ns_2pc]
        xs_k2 = [int(x) for x in ks_2pc]
        for m in ['POETIC', 'POETIC-slow', 'PrivCO']:
            st = STYLES[m]
            rt_n = [real_2pc['N_sweep'][x][m]['runtime_ms_mean'] for x in ns_2pc]
            rt_k = [real_2pc['k_sweep'][x][m]['runtime_ms_mean'] for x in ks_2pc]
            mb_n = [real_2pc['N_sweep'][x][m]['comm_mb'] for x in ns_2pc]
            axes[0, 0].plot(xs_n2, rt_n, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            axes[0, 1].plot(xs_k2, rt_k, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            axes[0, 2].plot(xs_n2, mb_n, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])

        axes[0, 0].set_title(r'(a) 2-Process TCP Runtime vs. $N$ (LAN)', fontweight='bold')
        axes[0, 0].set_xlabel('Number of Workers ($N$)'); axes[0, 0].set_ylabel('Wall-Clock Runtime (ms)')
        axes[0, 0].set_yscale('log'); axes[0, 0].legend(loc='upper left', fontsize=8.8, frameon=True)
        axes[0, 1].set_title(r'(b) 2-Process TCP Runtime vs. $k$ ($N=2000$)', fontweight='bold')
        axes[0, 1].set_xlabel('Selected Winners ($k$)'); axes[0, 1].set_ylabel('Wall-Clock Runtime (ms)')
        axes[0, 1].set_yscale('log')
        axes[0, 2].set_title(r'(c) Real TCP Socket Traffic vs. $N$', fontweight='bold')
        axes[0, 2].set_xlabel('Number of Workers ($N$)'); axes[0, 2].set_ylabel('Wire Bytes (MB/round)')
        axes[0, 2].set_yscale('log')

        wan = real_2pc['WAN_1ms']
        ws_n = sorted(wan.keys(), key=int)
        for m in ['POETIC', 'POETIC-slow']:
            st = STYLES[m]
            w_rt = [wan[x][m]['runtime_ms'] for x in ws_n]
            axes[1, 0].plot([int(x) for x in ws_n], w_rt, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
        axes[1, 0].set_title(r'(d) 2-Process Emulated WAN (1 ms RTT)', fontweight='bold')
        axes[1, 0].set_xlabel('Number of Workers ($N$)'); axes[1, 0].set_ylabel('End-to-End WAN Runtime (ms)')
        axes[1, 0].legend(loc='upper left', fontsize=8.8, frameon=True)

        ds = 'NYC'
        n_keys = sorted(eff[ds]['N'].keys(), key=int)
        xs_n = [int(x) for x in n_keys]
        for m in ['POETIC', 'POETIC-slow', 'PrivCO']:
            st = STYLES[m]
            axes[1, 1].plot(xs_n, [eff[ds]['N'][x][m]['mean_rt_ms_mean'] for x in n_keys],
                            color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            axes[1, 2].plot(xs_n, [eff[ds]['N'][x][m]['mean_comm_mb_mean'] for x in n_keys],
                            color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
        axes[1, 1].set_title(r'(e) Protocol Model Latency ($0.1$ms/cmp, NYC)', fontweight='bold')
        axes[1, 1].set_xlabel('Number of Workers ($N$)'); axes[1, 1].set_ylabel('Modeled Runtime (ms)')
        axes[1, 1].set_yscale('log')
        axes[1, 2].set_title(r'(f) Protocol Model Comm. Cost (NYC)', fontweight='bold')
        axes[1, 2].set_xlabel('Number of Workers ($N$)'); axes[1, 2].set_ylabel('Modeled Comm. (MB/round)')
        axes[1, 2].set_yscale('log')
    else:
        for row, ds in enumerate(['NYC', 'TDrive']):
            ds_lbl = 'NYC Taxi' if ds == 'NYC' else 'T-Drive'
            n_keys = sorted(eff[ds]['N'].keys(), key=int)
            k_keys = sorted(eff[ds]['k'].keys(), key=int)
            xs_n = [int(x) for x in n_keys]
            xs_k = [int(x) for x in k_keys]
            off = row * 3
            for m in ['POETIC', 'POETIC-slow', 'PrivCO']:
                st = STYLES[m]
                axes[row, 0].plot(xs_n, [eff[ds]['N'][x][m]['mean_rt_ms_mean'] for x in n_keys], color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
                axes[row, 1].plot(xs_k, [eff[ds]['k'][x][m]['mean_rt_ms_mean'] for x in k_keys], color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
                axes[row, 2].plot(xs_n, [eff[ds]['N'][x][m]['mean_comm_mb_mean'] for x in n_keys], color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'], lw=st['lw'])
            axes[row, 0].set_title(rf"({chr(97+off)}) Runtime vs. $N$ ({ds_lbl})", fontweight='bold'); axes[row, 0].set_yscale('log')
            axes[row, 1].set_title(rf"({chr(98+off)}) Runtime vs. $k$ ({ds_lbl})", fontweight='bold'); axes[row, 1].set_yscale('log')
            axes[row, 2].set_title(rf"({chr(99+off)}) Comm. Cost vs. $N$ ({ds_lbl})", fontweight='bold'); axes[row, 2].set_yscale('log')
            if row == 0:
                axes[row, 0].legend(loc='upper left', fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_efficiency_icde.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig_efficiency_icde.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig_efficiency_icde.pdf")

    # ── Fig. 14: fig_sensitivity_analysis.pdf (1 x 4) ──────────────────────
    sens = s4['sensitivity']
    specs = [
        ('g', r'(a) Subgroup Size $g$ ($c=g/5$)', r'$g$', '50'),
        ('lambda', r'(b) Stability Penalty $\lambda$', r'$\lambda$', '2.0'),
        ('beta', r'(c) Reputation Weight $\beta$', r'$\beta$', '1.2'),
        ('p_audit', r'(d) Audit Probability $p_{\text{audit}}$', r'$p_{\text{audit}}$', '0.4'),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.1))
    for ax, (pname, title, xlab, def_v) in zip(axes, specs):
        if pname not in sens:
            continue
        pkeys = sorted(sens[pname].keys(), key=float)
        xs = np.arange(len(pkeys))
        vals = [sens[pname][k]['final_val_mean'] / 1e6 for k in pkeys]
        errs = [sens[pname][k]['mean_esterr_mean'] for k in pkeys]
        ax.plot(xs, vals, color='#003366', marker='o', lw=2.2, label='Utility ($10^6$)')
        ax.set_ylabel(r'Cumulative Utility ($\times 10^6$)', color='#003366')
        ax.set_ylim(118.0, 129.5)
        ax.tick_params(axis='y', labelcolor='#003366')
        ax.set_xticks(xs); ax.set_xticklabels(pkeys)
        ax.set_xlabel(xlab); ax.set_title(title, fontweight='bold')
        if def_v in pkeys:
            ax.axvline(pkeys.index(def_v), color='gray', ls='--', alpha=0.6)
        ax2 = ax.twinx()
        ax2.plot(xs, errs, color='#c0392b', marker='s', ls='--', lw=1.8, label='EstErr')
        ax2.set_ylabel('Mean EstErr', color='#c0392b')
        ax2.set_ylim(1.58, 1.80)
        ax2.tick_params(axis='y', labelcolor='#c0392b')
        ax2.spines['top'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_sensitivity_analysis.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(OUT_DIR, 'fig_sensitivity_analysis.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print("Saved fig_sensitivity_analysis.pdf")


if __name__ == '__main__':
    s1 = load_json('results/vldb_stage1.json')
    if s1: plot_stage1_figures(s1)
    s2 = load_json('results/vldb_stage2.json')
    if s2: plot_stage2_figures(s2)
    s3 = load_json('results/vldb_stage3.json')
    if s3: plot_stage3_figures(s3)
    s4 = load_json('results/vldb_stage4.json')
    if s4: plot_stage4_figures(s4)
