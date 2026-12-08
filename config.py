# src/config.py
import os
import numpy as np


class Config:
    # --- Run Mode ---
    QUICK_TEST_MODE = False  # True: fast smoke test, False: full benchmark

    # --- Simulation Parameters ---
    TOTAL_ROUNDS = 5000
    DEFAULT_NUM_WORKERS = 2000
    DEFAULT_NUM_WINNERS = 20

    # --- POETIC Learning Parameters ---
    LEARNING_RATE = 0.15
    WEIGHT_FLOOR = 0.0
    WEIGHT_CAP = 5.0
    FEEDBACK_MAX_CLIP = 5.0
    PHYSICAL_UTILITY_SCALE = 900.0
    PHYSICAL_COST_SCALE = 100.0
    # --- Exploration Parameters ---
    EXPLORATION_EPSILON = 0.05
    ELITE_POOL_FACTOR = 3
    EXPLORATION_BID_CAP = 1.5

    # --- StabRep Reputation Parameters ---
    REPUTATION_LEARNING_RATE = 0.15     # eta_R
    VARIANCE_LEARNING_RATE = 0.20       # eta_v
    STABILITY_PENALTY_LAMBDA = 2.0      # lambda
    REPUTATION_BONUS_FACTOR = 1.2       # beta

    # --- Worker & Task Properties ---
    BASE_QUALITY_RANGE = (1.0, 4.8)
    UNIT_COST_FACTOR_RANGE = (0.2, 0.5)
    NON_STATIONARY_SWITCH_PROB = 0.02
    TASK_DIFFICULTY_RANGE = (1.0, 5.0)

    # --- Privacy Parameters (Worker-Level DP with Epoch Budgeted Filter) ---
    DEFAULT_EPSILON = 1.0
    LAPLACE_SENSITIVITY = 5.0
    MAX_PARTICIPATION_CAP = 50          # T_max per worker across T rounds
    NUM_PRIVACY_EPOCHS = 10             # E epochs (each 500 rounds, aligning at drift t=2500)
    AUDIT_PROB = 0.40                   # subsampling rate after cold-start audit in epoch

    # --- Two-Stage Selection Parameters ---
    DEFAULT_GROUP_SIZE = 50             # g: subgroup size (matches Table 2 & Prop. 1)
    WINNERS_PER_GROUP = 10              # c: local quota per subgroup

    # --- Analytical SMPC Cost Constants ---
    SMPC_COMM_OVERHEAD_PER_COMPARE_MB = 0.0001
    SMPC_RUNTIME_PER_COMPARE_MS = 0.1
    NETWORK_LATENCY_MS = 40

    # --- Data File Paths ---
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Auto-resolve DATA_DIR whether data files live under ./data or directly in BASE_DIR
    DATA_DIR = (os.path.join(BASE_DIR, 'data')
                if os.path.exists(os.path.join(BASE_DIR, 'data'))
                else BASE_DIR)

    PROCESSED_DATA_FILENAME = 'processed_tdrive.parquet'
    CONTEXT_MAPS_FILENAME = 'context_maps.pkl'
    NYC_DATA_FILENAME = 'processed_nyc_with_grid.parquet'
    NYC_CONTEXT_FILENAME = 'context_maps_nyc.pkl'

    # --- Visualization & Output Paths ---
    RESULTS_DIR = os.path.join('results', 'experiment_data')
    FIGURES_DIR = os.path.join('results', 'figures')
    LOGS_DIR = 'logs'
    FIG_DPI = 300
    FIG_SIZE = (10, 6)
    COLOR_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
                     '#17becf']
    MODEL_STYLES = {
        "POETIC": {'color': '#d62728', 'linestyle': '-', 'marker': 'o', 'zorder': 10},
        "POETIC-slow": {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's', 'zorder': 9},
        "POETIC-No-Adaptive": {'color': '#2ca02c', 'linestyle': ':', 'marker': 'p', 'zorder': 8},
        "PrivCO": {'color': '#1f77b4', 'linestyle': '-.', 'marker': '^', 'zorder': 7},
        "OPPS-adapted": {'color': '#9467bd', 'linestyle': '-', 'marker': 'x', 'zorder': 6},
        "Incentivized FL-SC": {'color': '#8c564b', 'linestyle': '--', 'marker': 'd', 'zorder': 5},
        "Truthful-DP-MAB": {'color': '#e377c2', 'linestyle': ':', 'marker': '*', 'zorder': 4},
        "Non-Private Optimal": {'color': 'black', 'linestyle': '-', 'marker': '', 'zorder': 11},
        "Random": {'color': 'grey', 'linestyle': ':', 'marker': '.', 'zorder': 3},
        "Exp 6.4 (Ours)": {'color': '#d62728', 'linestyle': '-', 'marker': 'o', 'zorder': 10},

        # Ablation variant 1
        "Exp 6.5 (Ablation 1)": {'color': '#2ca02c', 'linestyle': '--', 'marker': 's', 'zorder': 9},

        # Ablation variant 2
        "Exp 6.6 (Ablation 2)": {'color': '#1f77b4', 'linestyle': '-.', 'marker': '^', 'zorder': 8},
    }

    # --- Experiment Sweep Ranges ---
    N_RANGE = [ 100, 200, 500, 1000,2000,5000]
    EFFICIENCY_N_RANGE = [ 100, 200, 500, 1000, 2000,5000]
    K_RANGE = [10, 20, 50, 100]
    EPSILON_RANGE = [0.1, 0.5, 1.0, 5.0, 10.0, np.inf]


    TIME_HORIZON_RANGE = [100, 200, 500, 1000, 2000,5000]
    # --- Baseline Hyperparameters ---
    FL_SC_CONTRIBUTION_LAMBDA = 0.05
    FL_SC_BASE_REWARD = 10.0
    FL_SC_DP_EPSILON_FACTOR = 0.5
    MAB_UCB_C = 0.5
    MAB_MIN_PULLS = 5
    MAB_BASE_PAYMENT = 10.0
    OPPS_GAMMA = 0.90

    # --- Quick Test Settings ---
    NUM_ROUNDS_FOR_QUICK_TEST = 50
    NUM_WORKERS_FOR_QUICK_TEST = 100

    SENSITIVITY_LR_RANGE = [0.001, 0.005, 0.01, 0.05, 0.1]  # LEARNING_RATE
    SENSITIVITY_EPSILON_RANGE = [0.01, 0.05, 0.1, 0.2, 0.5]  # EXPLORATION_EPSILON
    SENSITIVITY_FACTOR_RANGE = [1.5, 2, 3, 5, 10]  # ELITE_POOL_FACTOR
    SENSITIVITY_REP_LR_RANGE = [0.001, 0.005, 0.01, 0.05, 0.1]  # REPUTATION_LEARNING_RATE
    SENSITIVITY_REP_BETA_RANGE = [0.0, 0.05, 0.1, 0.2, 0.5]

    # --- Adaptive worker behavior ---
    WORKER_HISTORY_WINDOW = 10   # sliding window length for bid/utility history
    REJECTION_THRESHOLD = 3      # consecutive rejections before underbid pressure