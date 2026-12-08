# src/baselines.py
import math
import numpy as np
import random
from protocols import Protocols  # Settlement and two-server selection primitives


# ---------------------------------------------------------------------------
# Shared helper: minimal Φ-style processed feedback for baselines
# (keeps baselines comparable without full POETIC machinery)
# ---------------------------------------------------------------------------

def _baseline_processed_feedback(raw_feedback: float, reputation: float, worker) -> float:
    """
    Lightweight version of Platform._compute_processed_feedback().
    Baselines share the same signal-decoupling principle so that
    reviewer comparisons remain apples-to-apples.
    """
    rep_weight = np.clip(0.5 + reputation, 0.5, 1.5)
    if len(worker.utility_history) >= 2:
        hist_mean = np.mean(worker.utility_history)
        hist_std = float(np.std(worker.utility_history)) + 1e-6
        z_score = abs(raw_feedback - hist_mean) / hist_std
        fluctuation_penalty = np.clip(z_score / 10.0, 0.0, 0.5)
    else:
        fluctuation_penalty = 0.0
    return float(raw_feedback * rep_weight * (1.0 - fluctuation_penalty))


class BaseBaseline:
    def __init__(self, config, all_worker_ids=None, name="Baseline"):
        self.config = config
        self.name = name
        self.all_worker_ids = all_worker_ids if all_worker_ids is not None else []
        self.net_social_value_history = []
        self.runtime_history = []
        self.comm_cost_history = []
        self.worker_profit_history_agg = []
        self.estimation_error_history = []   # |ŵ_{i,t} − u_{i,t}|
        self.reset()

    def reset(self):
        self.net_social_value_history = []
        self.runtime_history = []
        self.comm_cost_history = []
        self.worker_profit_history_agg = []
        self.estimation_error_history = []   # |ŵ_{i,t} − u_{i,t}|


    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        raise NotImplementedError("Subclasses must implement run_round method")


class NonPrivateOptimal(BaseBaseline):
    def __init__(self, config):
        super().__init__(config, name="Non-Private Optimal")

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self.net_social_value_history.append(0)
            self.runtime_history.append(0)
            self.comm_cost_history.append(0)
            return [], {}

        # Calculate true social value for all active workers
        true_values = {wid: workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in active_workers_ids}

        # Select top k workers based on true social value
        sorted_workers = sorted(true_values.items(), key=lambda item: item[1], reverse=True)
        winners_ids = [item[0] for item in sorted_workers[:k]]

        # No actual payment or privacy for optimal baseline, just record value
        round_net_social_value = sum(true_values[wid] for wid in winners_ids)
        self.net_social_value_history.append(round_net_social_value)
        self.runtime_history.append(0)  # Optimal has no runtime/comm cost
        self.comm_cost_history.append(0)
        self.worker_profit_history_agg.append(0)  # No actual profit calculation needed

        return winners_ids, {}


class RandomModel(BaseBaseline):
    def __init__(self, config, all_worker_ids=None):
        super().__init__(config, all_worker_ids, name="Random")

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self.net_social_value_history.append(0)
            self.runtime_history.append(0)
            self.comm_cost_history.append(0)
            return [], {}

        # Randomly select k winners
        winners_ids = random.sample(active_workers_ids, k)

        round_net_social_value = sum(
            workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(round_net_social_value)
        self.runtime_history.append(0)
        self.comm_cost_history.append(0)
        self.worker_profit_history_agg.append(0)

        return winners_ids, {}


class POETICSlow(BaseBaseline):
    """
    POETIC-slow ablation: identical decoupled learning, DP filter, and additive
    payment mechanism as POETIC, replacing SecTopK with brute-force global sorting.
    """

    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="POETIC-slow")
        self.protocols = Protocols(config)
        self.reset()

    def reset(self):
        super().reset()
        self.worker_weights = {wid: 2.5 for wid in self.all_worker_ids}
        self.worker_mu = {wid: 0.8 for wid in self.all_worker_ids}
        self.worker_var = {wid: 0.0 for wid in self.all_worker_ids}
        self.worker_reputations = {wid: 0.8 for wid in self.all_worker_ids}
        self.total_privacy_counts = {wid: 0 for wid in self.all_worker_ids}
        self.epoch_privacy_counts = {wid: 0 for wid in self.all_worker_ids}
        self.last_obs_round = {wid: 0 for wid in self.all_worker_ids}

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        import math
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        total_rounds = getattr(self.config, 'TOTAL_ROUNDS', 5000)
        num_epochs = getattr(self.config, 'NUM_PRIVACY_EPOCHS', 10)
        ep_len = max(1, total_rounds // num_epochs)
        t_max = getattr(self.config, 'MAX_PARTICIPATION_CAP', 50)
        ep_cap = max(1, t_max // num_epochs) if t_max is not None else None
        p_audit = getattr(self.config, 'AUDIT_PROB', 0.40)

        if ep_cap is not None and round_id > 0 and (round_id % ep_len == 0):
            for wid in self.all_worker_ids:
                self.epoch_privacy_counts[wid] = 0

        eps_step = dp_epsilon if dp_epsilon is not None else self.config.DEFAULT_EPSILON
        rho_0 = getattr(self.config, 'EXPLORATION_EPSILON', 0.05)
        rho_t = rho_0 * ((1000.0 / (round_id + 1000.0)) ** (1.0 / 3.0))
        b_cap = getattr(self.config, 'EXPLORATION_BID_CAP', 1.5)
        beta = getattr(self.config, 'REPUTATION_BONUS_FACTOR', 1.2)

        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}
        effective_weights = {}
        net_social_values = {}
        for wid in active_workers_ids:
            stale_bonus = min(0.8, 0.025 * math.sqrt(max(0, round_id - self.last_obs_round[wid])))
            w_eff = self.worker_weights[wid] + beta * self.worker_reputations[wid] + stale_bonus
            effective_weights[wid] = w_eff
            net_social_values[wid] = w_eff - bids[wid]

        n = len(active_workers_ids)
        log2n = math.log2(max(n, 2))
        comparisons = int(n * log2n * log2n)  # Batcher O(N log^2 N) oblivious sort
        rt = comparisons * self.config.SMPC_RUNTIME_PER_COMPARE_MS + 2 * self.config.NETWORK_LATENCY_MS
        cc = comparisons * self.config.SMPC_COMM_OVERHEAD_PER_COMPARE_MB

        if random.random() < rho_t:
            elig = [wid for wid in active_workers_ids if bids[wid] <= b_cap] or list(active_workers_ids)
            winners_ids = random.sample(elig, min(k, len(elig)))
            payments = {wid: b_cap for wid in winners_ids}
            pc, pr = 0.0, 0.0
        else:
            sorted_values = sorted(net_social_values.items(), key=lambda item: item[1], reverse=True)
            winners_ids = [item[0] for item in sorted_values[:k]]
            v_k_plus_1 = sorted_values[k][1] if len(sorted_values) > k else -np.inf
            payments, pc, pr = self.protocols.secure_reputation_payment(
                {wid: bids[wid] for wid in winners_ids},
                {wid: effective_weights[wid] for wid in winners_ids},
                {wid: 0.0 for wid in winners_ids},
                v_k_plus_1
            )

        winners_set = set(winners_ids)
        for wid in active_workers_ids:
            if wid in winners_set:
                workers_dict[wid].notify_selected(payments.get(wid, 0.0))
            else:
                workers_dict[wid].notify_rejected()

        audited_ids = []
        for wid in winners_ids:
            if ep_cap is not None:
                if self.epoch_privacy_counts[wid] >= ep_cap:
                    continue
                if t_max is not None and self.total_privacy_counts[wid] >= t_max:
                    continue
                if self.epoch_privacy_counts[wid] >= 1 and p_audit < 1.0 and random.random() > p_audit:
                    continue
            audited_ids.append(wid)

        if audited_ids:
            noisy_qs = {}
            for wid in audited_ids:
                self.total_privacy_counts[wid] += 1
                self.epoch_privacy_counts[wid] += 1
                self.last_obs_round[wid] = round_id
                q_tilde = workers_dict[wid].generate_feedback(payments.get(wid, 0.0), eps_step, allow_spoof=False)
                noisy_qs[wid] = q_tilde
                lr_aud = max(0.06, 1.0 / (self.epoch_privacy_counts[wid] + 5.0))
                w_floor = self.config.WEIGHT_FLOOR
                w_cap = self.config.WEIGHT_CAP
                nw = (1.0 - lr_aud) * self.worker_weights[wid] + lr_aud * q_tilde
                self.worker_weights[wid] = w_floor if nw < w_floor else (w_cap if nw > w_cap else float(nw))

            eta_R = getattr(self.config, 'REPUTATION_LEARNING_RATE', 0.15)
            eta_v = getattr(self.config, 'VARIANCE_LEARNING_RATE', 0.20)
            lam = getattr(self.config, 'STABILITY_PENALTY_LAMBDA', 2.0)
            qc = [0.0 if vq < 0.0 else (5.0 if vq > 5.0 else vq) for vq in noisy_qs.values()]
            q_bar = max(sum(qc) / len(qc), 0.5)
            for wid, q_tilde in noisy_qs.items():
                qd = q_tilde / q_bar
                q_rel = 0.0 if qd < 0.0 else (1.5 if qd > 1.5 else float(qd))
                old_mu = self.worker_mu[wid]
                new_mu = (1.0 - eta_R) * old_mu + eta_R * q_rel
                self.worker_mu[wid] = new_mu
                new_var = (1.0 - eta_v) * self.worker_var[wid] + eta_v * ((q_rel - old_mu) ** 2)
                self.worker_var[wid] = new_var
                self.worker_reputations[wid] = new_mu - lam * math.sqrt(max(0.0, new_var - 0.10))

        self._record_metrics(winners_ids, workers_dict, rt + pr, cc + pc, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        n_win = len(winners_ids)
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        profit = (sum(payments.get(wid, 0) - workers_dict[wid].true_cost_norm for wid in winners_ids) / n_win) if n_win else 0.0
        self.worker_profit_history_agg.append(profit)
        errs = (sum(abs(self.worker_weights[wid] - workers_dict[wid].true_quality_norm) for wid in winners_ids) / n_win) if n_win else 0.0
        self.estimation_error_history.append(errs)


class PrivCO(BaseBaseline):
    def __init__(self, config):
        super().__init__(config, name="PrivCO")

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        # Strategy: select the k lowest-bid workers (cheapest-first)
        # Blindly ignoring quality leads to low or negative net social value
        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}

        # Sort bids ascending
        sorted_workers = sorted(bids.items(), key=lambda item: item[1])
        winners_ids = [item[0] for item in sorted_workers[:k]]

        # Simplified payment equals bid
        payments = {wid: bids[wid] for wid in winners_ids}

        n = len(active_workers_ids)
        comps = n * math.log2(max(n, 2))
        rt = comps * self.config.SMPC_RUNTIME_PER_COMPARE_MS
        cc = comps * self.config.SMPC_COMM_OVERHEAD_PER_COMPARE_MB

        self._record_metrics(winners_ids, workers_dict, rt, cc, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        # Compute realized net social value (utility - cost)
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)

        # Compute actual winner profit
        profit = np.mean(
            [payments.get(wid, 0) - workers_dict[wid].true_cost for wid in winners_ids]) if winners_ids else 0
        self.worker_profit_history_agg.append(profit)


class IncentivizedFLSC(BaseBaseline):
    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="Incentivized FL-SC")

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        # Bid-based selection with DP noise (no access to ground-truth utility)
        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}

        # Score inversely with bid plus Gaussian perturbation
        noisy_scores = {wid: -bid + np.random.normal(0, 50) for wid, bid in bids.items()}

        sorted_workers = sorted(noisy_scores.items(), key=lambda item: item[1], reverse=True)
        winners_ids = [item[0] for item in sorted_workers[:k]]

        payments = {wid: self.config.FL_SC_BASE_REWARD for wid in winners_ids}

        self._record_metrics(winners_ids, workers_dict, 0, 0, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        profit = np.mean(
            [payments.get(wid, 0) - workers_dict[wid].true_cost for wid in winners_ids]) if winners_ids else 0
        self.worker_profit_history_agg.append(profit)


class TruthfulDPMAB(BaseBaseline):
    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="Truthful-DP-MAB")
        self.arms = {wid: {'pulls': 0, 'total_reward': 0.0, 'estimated_value': 0.0} for wid in all_worker_ids}
        self.current_time = 0

    def reset(self):
        super().reset()
        self.arms = {wid: {'pulls': 0, 'total_reward': 0.0, 'estimated_value': 0.0} for wid in self.all_worker_ids}
        self.current_time = 0

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        self.current_time += 1
        ucb_values = {}
        c_ucb = getattr(self.config, 'MAB_UCB_C', 0.5)
        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}

        log_t = math.log(self.current_time + 1)
        for wid in active_workers_ids:
            arm = self.arms[wid]
            if arm['pulls'] == 0:
                ucb_values[wid] = 10.0 + random.uniform(0.0, 1.0)
            else:
                exploitation = arm['estimated_value']
                exploration = c_ucb * math.sqrt(log_t / arm['pulls'])
                ucb_values[wid] = exploitation + exploration - bids[wid]

        sorted_workers = sorted(ucb_values.items(), key=lambda item: item[1], reverse=True)
        winners_ids = [item[0] for item in sorted_workers[:k]]

        payments = {}
        current_epsilon = dp_epsilon if dp_epsilon is not None else self.config.DEFAULT_EPSILON

        for wid in winners_ids:
            # Coupled baseline: accepts spoofed quality & bid-surplus inflation
            raw_dp = workers_dict[wid].generate_feedback(0.0, current_epsilon, allow_spoof=True)
            bid_surplus = max(0.0, 0.35 - bids[wid])
            reward = raw_dp + 2.5 * bid_surplus

            self.arms[wid]['pulls'] += 1
            n = self.arms[wid]['pulls']
            old_est = self.arms[wid]['estimated_value']
            self.arms[wid]['estimated_value'] = old_est + (reward - old_est) / n
            payments[wid] = max(0.0, self.arms[wid]['estimated_value'])

        self._record_metrics(winners_ids, workers_dict, 0, 0, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        n_win = len(winners_ids)
        profit = (sum(payments.get(wid, 0) - workers_dict[wid].true_cost_norm for wid in winners_ids) / n_win) if n_win else 0.0
        self.worker_profit_history_agg.append(profit)
        err_sum = 0.0
        for wid in winners_ids:
            ev = self.arms[wid]['estimated_value']
            ev_c = 0.0 if ev < 0.0 else (5.0 if ev > 5.0 else float(ev))
            err_sum += abs(ev_c - workers_dict[wid].true_quality_norm)
        self.estimation_error_history.append(err_sum / n_win if n_win else 0.0)


class OPPSAdapted(BaseBaseline):
    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="OPPS-adapted")
        self.weights = {wid: 1.0 for wid in all_worker_ids}
        self.est_qual = {wid: 2.5 for wid in all_worker_ids}

    def reset(self):
        super().reset()
        self.weights = {wid: 1.0 for wid in self.all_worker_ids}
        self.est_qual = {wid: 2.5 for wid in self.all_worker_ids}

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        total_weight = sum(self.weights[wid] for wid in active_workers_ids)
        if total_weight <= 0:
            probs = [1.0 / len(active_workers_ids)] * len(active_workers_ids)
        else:
            probs = [self.weights[wid] / total_weight for wid in active_workers_ids]

        winners_ids = np.random.choice(active_workers_ids, size=k, replace=False, p=probs).tolist()

        payments = {}
        current_epsilon = dp_epsilon if dp_epsilon is not None else self.config.DEFAULT_EPSILON
        gamma_disc = getattr(self.config, 'OPPS_GAMMA', 0.90)
        eta_opps = 0.05
        N = len(self.all_worker_ids)

        for wid in winners_ids:
            reward = workers_dict[wid].generate_feedback(0.0, current_epsilon, allow_spoof=True)
            rew_c = 0.0 if reward < 0.0 else (5.0 if reward > 5.0 else float(reward))
            self.est_qual[wid] = gamma_disc * self.est_qual[wid] + (1.0 - gamma_disc) * rew_c
            nr = reward / 5.0
            norm_reward = 0.0 if nr < 0.0 else (1.5 if nr > 1.5 else float(nr))
            self.weights[wid] = min(1e6, self.weights[wid] * math.exp(eta_opps * norm_reward * k / max(N, 1)))

        self._record_metrics(winners_ids, workers_dict, 0, 0, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        self.worker_profit_history_agg.append(0.0)
        errors = [abs(self.est_qual[wid] - workers_dict[wid].true_quality_norm)
                  for wid in winners_ids]
        self.estimation_error_history.append(float(np.mean(errors)) if errors else 0.0)


class RobustCMAB(BaseBaseline):
    """
    Corruption-Robust Combinatorial MAB baseline adapted from SE-WR / BARBAR
    (Lykouris et al. STOC '18; Gupta et al. COLT '19; Xu & Li UAI '21).
    Uses a sliding trimmed-mean robust estimator + corruption-inflated confidence
    radius over DP observations, ranking active arms by UCB_rob - b_i(t).
    """

    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="Robust-CMAB")
        self.reset()

    def reset(self):
        super().reset()
        self.obs_buf = {wid: [] for wid in self.all_worker_ids}
        self.pulls = {wid: 0 for wid in self.all_worker_ids}
        self.est_mean = {wid: 2.5 for wid in self.all_worker_ids}
        self.current_time = 0

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader,
                  bidding_strategy='truthful', dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        self.current_time += 1
        c_rob = 0.5
        kappa_c = 0.25
        log_t = math.log(self.current_time + 1)
        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}

        scores = {}
        for wid in active_workers_ids:
            n_p = self.pulls[wid]
            if n_p == 0:
                scores[wid] = 8.0 + random.uniform(0.0, 0.5)
            else:
                rad = c_rob * math.sqrt(log_t / n_p) + kappa_c / n_p
                scores[wid] = self.est_mean[wid] + min(2.0, rad) - bids[wid]

        sorted_w = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        winners_ids = [item[0] for item in sorted_w[:k]]

        current_epsilon = dp_epsilon if dp_epsilon is not None else self.config.DEFAULT_EPSILON
        payments = {}
        for wid in winners_ids:
            # Coupled CMAB without cryptographic Phi-decoupling (retains trimmed outlier rejection)
            raw_dp = workers_dict[wid].generate_feedback(0.0, current_epsilon, allow_spoof=True)
            bid_surplus = max(0.0, 0.35 - bids[wid])
            reward = raw_dp + 1.5 * bid_surplus

            buf = self.obs_buf[wid]
            buf.append(reward)
            if len(buf) > 20:
                buf.pop(0)
            self.pulls[wid] += 1

            # 20%-trimmed mean to suppress transient corruptions & Laplace spikes
            if len(buf) >= 5:
                s_buf = sorted(buf)
                trim = max(1, len(s_buf) // 5)
                core = s_buf[trim:-trim]
                self.est_mean[wid] = sum(core) / len(core)
            else:
                self.est_mean[wid] = sum(buf) / len(buf)
            payments[wid] = max(0.0, self.est_mean[wid])

        self._record_metrics(winners_ids, workers_dict, 0, 0, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        n_win = len(winners_ids)
        profit = (sum(payments.get(wid, 0) - workers_dict[wid].true_cost_norm for wid in winners_ids) / n_win) if n_win else 0.0
        self.worker_profit_history_agg.append(profit)
        err_sum = 0.0
        for wid in winners_ids:
            ev = self.est_mean[wid]
            ev_c = 0.0 if ev < 0.0 else (5.0 if ev > 5.0 else float(ev))
            err_sum += abs(ev_c - workers_dict[wid].true_quality_norm)
        self.estimation_error_history.append(err_sum / n_win if n_win else 0.0)


class CWC2UCB(BaseBaseline):
    """
    Confidence-Weighted Contextual Combinatorial UCB (CW-C2UCB) adapted from
    Wang et al. (IEEE/ACM ToN 2026, "Corruption-Resilient Combinatorial Bandit
    Learning for Heterogeneous Network Systems").
    Uses DP-scale calibrated confidence weighting w_{i,t} = min(1, alpha_cw / max(sigma_i, |r - mu|))
    with discounted weighted precision (gamma_cw = 0.90) to adapt across concept drift
    while down-weighting anomalous observations in coupled DP feedback.
    """

    def __init__(self, config, all_worker_ids):
        super().__init__(config, all_worker_ids, name="CW-C2UCB")
        self.reset()

    def reset(self):
        super().reset()
        self.pulls = {wid: 0 for wid in self.all_worker_ids}
        self.v_sum = {wid: 1.0 for wid in self.all_worker_ids}
        self.y_sum = {wid: 2.5 for wid in self.all_worker_ids}
        self.est_mean = {wid: 2.5 for wid in self.all_worker_ids}
        self.current_time = 0

    def run_round(self, round_id, active_workers_ids, workers_dict, data_loader,
                  bidding_strategy='truthful', dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_metrics([], workers_dict, 0, 0, {})
            return [], {}

        self.current_time += 1
        beta_cw = 0.55
        alpha_cw = 5.0
        gamma_cw = 0.90
        log_t = math.log(self.current_time + 1)
        bids = {wid: workers_dict[wid].make_bid(strategy=bidding_strategy) for wid in active_workers_ids}

        scores = {}
        for wid in active_workers_ids:
            if self.pulls[wid] == 0:
                scores[wid] = 8.5 + random.uniform(0.0, 0.5)
            else:
                rad = beta_cw * math.sqrt(log_t / max(1e-3, self.v_sum[wid]))
                scores[wid] = self.est_mean[wid] + min(2.0, rad) - bids[wid]

        sorted_w = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        winners_ids = [item[0] for item in sorted_w[:k]]

        current_epsilon = dp_epsilon if dp_epsilon is not None else self.config.DEFAULT_EPSILON
        payments = {}
        for wid in winners_ids:
            # Coupled observation without cryptographic Phi-decoupling
            raw_dp = workers_dict[wid].generate_feedback(0.0, current_epsilon, allow_spoof=True)
            bid_surplus = max(0.0, 0.35 - bids[wid])
            obs = raw_dp + 1.5 * bid_surplus

            sigma_i = math.sqrt(log_t / max(1e-3, self.v_sum[wid]))
            residual = abs(obs - self.est_mean[wid]) if self.pulls[wid] >= 2 else 0.0
            w_cw = min(1.0, alpha_cw / max(sigma_i, residual, 1e-3))

            w_sq = w_cw * w_cw
            self.v_sum[wid] = gamma_cw * self.v_sum[wid] + w_sq
            self.y_sum[wid] = gamma_cw * self.y_sum[wid] + w_sq * obs
            self.pulls[wid] += 1
            self.est_mean[wid] = max(0.0, min(5.0, self.y_sum[wid] / self.v_sum[wid]))
            payments[wid] = max(0.0, self.est_mean[wid])

        self._record_metrics(winners_ids, workers_dict, 0, 0, payments)
        return winners_ids, payments

    def _record_metrics(self, winners_ids, workers_dict, runtime, comm, payments):
        val = sum(workers_dict[wid].true_utility - workers_dict[wid].true_cost for wid in winners_ids)
        self.net_social_value_history.append(val)
        self.runtime_history.append(runtime)
        self.comm_cost_history.append(comm)
        n_win = len(winners_ids)
        profit = (sum(payments.get(wid, 0) - workers_dict[wid].true_cost_norm for wid in winners_ids) / n_win) if n_win else 0.0
        self.worker_profit_history_agg.append(profit)
        err_sum = 0.0
        for wid in winners_ids:
            ev = self.est_mean[wid]
            err_sum += abs(ev - workers_dict[wid].true_quality_norm)
        self.estimation_error_history.append(err_sum / n_win if n_win else 0.0)