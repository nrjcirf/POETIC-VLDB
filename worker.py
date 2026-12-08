# src/worker.py
import math
import numpy as np
import random


class Worker:
    def __init__(self, worker_id, config):
        self.id = worker_id
        self.config = config
        self.base_quality = random.uniform(*self.config.BASE_QUALITY_RANGE)
        self.unit_cost_factor = random.uniform(*self.config.UNIT_COST_FACTOR_RANGE)
        self.current_strategy = 'truthful'
        self.force_utility = None
        self.force_cost = None
        self.reset()

    def reset(self):
        self.online_status = 1.0
        self.true_quality_norm = 0.0   # q_i(t) in [0, 5.0]
        self.true_cost_norm = 0.0      # c_i(t) in [0.05, 1.0]
        self.true_utility = 0.0        # Physical grid workload U_{phys,i}(t)
        self.true_cost = 0.0           # Physical grid cost C_{phys,i}(t)
        self.reputation = 0.5

        # Adaptive behavior state (strategic delta_{i,t})
        self.consecutive_rejections = 0
        self.last_payment = None
        self._delta = 0.0

        self._window = None
        self.bid_history = []
        self.utility_history = []
        self.current_round = 0

    def notify_selected(self, payment: float):
        """Called by the platform after this worker wins a round."""
        self.last_payment = payment
        self.consecutive_rejections = 0

    def notify_rejected(self):
        """Called by the platform when this worker was active but NOT selected."""
        self.consecutive_rejections += 1

    def set_strategy(self, strategy: str):
        """Explicitly set the bidding/execution strategy."""
        self.current_strategy = strategy
        if strategy != 'truthful' and self.base_quality > 2.2:
            self.base_quality = random.uniform(0.4, 1.2)
            self.unit_cost_factor = random.uniform(0.10, 0.25)

    def _compute_delta(self) -> float:
        """Compute strategic bid distortion delta_{i,t} for adaptive best-response."""
        cost = self.true_cost_norm
        threshold = getattr(self.config, 'REJECTION_THRESHOLD', 3)
        if self.consecutive_rejections >= threshold:
            return -cost * 0.65
        if self.last_payment is not None and self.last_payment > cost * 1.2:
            return -cost * 0.20
        return 0.0

    def update_state_for_round(self, task_context, data_loader, current_round_id):
        self.current_round = current_round_id
        if self._window is None:
            self._window = getattr(self.config, 'WORKER_HISTORY_WINDOW', 10)

        if self.force_utility is not None:
            self.true_utility = self.force_utility
            self.true_cost = self.force_cost if self.force_cost is not None else self.true_utility * 0.8
            self.true_quality_norm = float(np.clip(self.true_utility / 100.0, 0.0, 5.0))
            self.true_cost_norm = float(np.clip(self.true_cost / 100.0, 0.05, 1.0))
            self.online_status = 1.0
            return

        total_rounds = getattr(self.config, 'TOTAL_ROUNDS', 5000)
        is_post_drift = current_round_id >= (total_rounds // 2)
        if is_post_drift and self.current_strategy == 'truthful':
            q_min, q_max = self.config.BASE_QUALITY_RANGE
            c_min, c_max = self.config.UNIT_COST_FACTOR_RANGE
            effective_quality = (q_min + q_max) - self.base_quality
            effective_cost_factor = (c_min + c_max) - self.unit_cost_factor
        else:
            effective_quality = self.base_quality
            effective_cost_factor = self.unit_cost_factor

        if random.random() < self.config.NON_STATIONARY_SWITCH_PROB:
            self.online_status = 0.85 if self.online_status == 1.0 else 1.0

        density = task_context.get('density', 1.0) if task_context is not None else 1.0
        importance = task_context.get('importance', 1.0) if task_context is not None else 1.0
        dens_factor = math.log1p(density) + 1.0
        imp_factor = math.log1p(importance) + 1.0

        raw_sm = 0.92 + 0.02 * dens_factor
        spatial_mod = 0.90 if raw_sm < 0.90 else (1.12 if raw_sm > 1.12 else raw_sm)
        q_norm = effective_quality * self.online_status * spatial_mod + random.gauss(0.0, 0.10)

        if self.current_strategy == 'oscillatory':
            q_norm = 4.7 if (current_round_id % 25) < 5 else 0.4
        elif self.current_strategy == 'monotonic_decay':
            if current_round_id < 100:
                q_norm = 4.6
            else:
                q_norm = max(0.4, 4.6 - 0.04 * (current_round_id - 100))

        self.true_quality_norm = 0.0 if q_norm < 0.0 else (5.0 if q_norm > 5.0 else float(q_norm))
        c_raw = effective_cost_factor + random.gauss(0.0, 0.02)
        self.true_cost_norm = 0.05 if c_raw < 0.05 else (1.0 if c_raw > 1.0 else float(c_raw))

        phys_u_scale = self.config.PHYSICAL_UTILITY_SCALE
        phys_c_scale = self.config.PHYSICAL_COST_SCALE
        self.true_utility = (self.true_quality_norm / 5.0) * phys_u_scale * dens_factor * random.uniform(0.8, 1.2)
        self.true_cost = self.true_cost_norm * phys_c_scale * imp_factor * random.uniform(0.8, 1.2)

        self.utility_history.append(self.true_quality_norm)
        if len(self.utility_history) > self._window:
            self.utility_history.pop(0)

        self._delta = self._compute_delta()

    def make_bid(self, strategy=None) -> float:
        use_strat = strategy if strategy is not None else self.current_strategy
        cost = self.true_cost_norm

        if use_strat == 'truthful':
            bid = cost
        elif use_strat in ('adaptive', 'adaptive_br'):
            bid = cost + self._delta
        elif use_strat == 'consistent_overbid':
            bid = cost * random.uniform(2.0, 3.0)
        elif use_strat == 'consistent_underbid':
            bid = cost * 0.5
        elif use_strat == 'random_overbid':
            bid = cost * random.uniform(1.5, 3.5)
        elif use_strat == 'forward_looking':
            bid = cost * 0.3 if self.current_round < (self.config.TOTAL_ROUNDS / 2) else cost * 2.5
        elif use_strat == 'utility_spoofer':
            bid = max(0.02, cost * 0.4)
        elif use_strat == 'oscillatory':
            bid = max(0.02, cost * 0.4) if (self.current_round % 25) < 5 else cost * 0.65
        elif use_strat == 'monotonic_decay':
            bid = max(0.02, cost * 0.4) if self.current_round < 100 else cost * 0.65
        else:
            bid = cost

        bid = max(0.02, float(bid))
        if self._window is not None:
            self.bid_history.append(bid)
            if len(self.bid_history) > self._window:
                self.bid_history.pop(0)
        return bid

    def generate_feedback(self, payment, epsilon, allow_spoof=False):
        feedback_signal = self.true_quality_norm
        if allow_spoof and self.current_strategy != 'truthful':
            feedback_signal += random.uniform(2.5, 4.0)

        if epsilon is None or epsilon == np.inf:
            return float(feedback_signal)
        scale = self.config.LAPLACE_SENSITIVITY / float(epsilon)
        return float(feedback_signal + np.random.laplace(0.0, scale))

    def compute_bid_volatility(self) -> float:
        if len(self.bid_history) < 2:
            return 0.0
        mean_bid = np.mean(self.bid_history)
        return float(np.std(self.bid_history) / mean_bid) if mean_bid >= 1e-9 else 0.0

    def compute_utility_stability(self) -> float:
        if len(self.utility_history) < 2:
            return 1.0
        mean_u = np.mean(self.utility_history)
        if mean_u < 1e-9:
            return 1.0
        cv = np.std(self.utility_history) / mean_u
        return float(1.0 - np.clip(cv, 0.0, 1.0))
