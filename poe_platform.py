# src/poe_platform.py
import math
import random
import logging
import numpy as np
from protocols import Protocols


class POEPlatform:
    """
    POETIC Evaluation & Payment Coordination Engine.
    Strictly enforces:
      - Cryptographic Phi-decoupling (W_i, R_i never depend on bids or plaintext utility_history)
      - Additive Scoring Auction: V_{i,t} = W_i(t) + beta * R_i(t) + bonus_i(t) - b_i(t)
      - Full-pool threshold exploration (Assumption 3 coverage + exact Ex-Post IC)
      - Epoch-budgeted worst-case Worker-Level DP Participation Filter (T_i(t) <= T_max)
      - Noise-debiased StabRep updated strictly from DP-sanitized quality observations
      - Winner-cohort normalized estimation error |W_i(t) - q_i(t)| over S_t
    """

    def __init__(self, config, all_worker_ids, name="POETIC",
                 use_reputation=True, use_exploration=True,
                 use_decoupled_learning=True, use_stability_reputation=True):
        self.config = config
        self.name = name
        self.protocols = Protocols(config)
        self.all_worker_ids = list(all_worker_ids)
        self.use_reputation = use_reputation
        self.use_exploration = use_exploration
        self.use_decoupled_learning = use_decoupled_learning
        self.use_stability_reputation = use_stability_reputation
        self.reset()

    def reset(self):
        self.net_social_value_history = []
        self.runtime_history = []
        self.comm_cost_history = []
        self.worker_profit_history_agg = []
        self.estimation_error_history = []      # Mean |W_i(t) - q_i(t)| over winners S_t
        self.manipulator_selection_history = []

        self.worker_weights = {wid: 2.5 for wid in self.all_worker_ids}
        self.worker_mu = {wid: 0.8 for wid in self.all_worker_ids}
        self.worker_var = {wid: 0.0 for wid in self.all_worker_ids}
        self.worker_reputations = {wid: 0.8 for wid in self.all_worker_ids}

        self.total_privacy_counts = {wid: 0 for wid in self.all_worker_ids}
        self.epoch_privacy_counts = {wid: 0 for wid in self.all_worker_ids}
        self.last_obs_round = {wid: 0 for wid in self.all_worker_ids}

    def run_round(self, round_id, active_workers_ids, workers_dict,
                  data_loader, bidding_strategy='truthful',
                  dp_epsilon=None, num_winners=None):
        k = num_winners if num_winners is not None else self.config.DEFAULT_NUM_WINNERS
        if not active_workers_ids or len(active_workers_ids) < k:
            self._record_empty_round()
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

        bids = {}
        for wid in active_workers_ids:
            strategy_to_use = bidding_strategy if bidding_strategy is not None else None
            bids[wid] = workers_dict[wid].make_bid(strategy=strategy_to_use)
        self.last_bids = bids

        beta = getattr(self.config, 'REPUTATION_BONUS_FACTOR', 1.2)
        effective_weights = {}
        net_social_values = {}
        for wid in active_workers_ids:
            rep = self.worker_reputations[wid] if self.use_reputation else 0.0
            stale_bonus = (min(0.8, 0.025 * math.sqrt(max(0, round_id - self.last_obs_round[wid])))
                           if self.use_exploration else 0.0)
            w_eff = self.worker_weights[wid] + (beta * rep) + stale_bonus
            effective_weights[wid] = w_eff
            net_social_values[wid] = w_eff - bids[wid]

        is_exploration = self.use_exploration and (random.random() < rho_t)
        if is_exploration:
            elig_pool = [wid for wid in active_workers_ids if bids[wid] <= b_cap]
            if len(elig_pool) < k:
                elig_pool = list(active_workers_ids)
            winners_ids = random.sample(elig_pool, min(k, len(elig_pool)))
            c_sel, t_sel = 0.0, 0.0
            payments = {wid: b_cap for wid in winners_ids}
            c_pay, t_pay = 0.0, 0.0
        else:
            winners_ids, v_k_plus_1, c_sel, t_sel = \
                self.protocols.secure_multistage_selection(net_social_values, k)
            payments, c_pay, t_pay = {}, 0.0, 0.0
            if winners_ids:
                payments, c_pay, t_pay = self.protocols.secure_reputation_payment(
                    {wid: bids[wid] for wid in winners_ids},
                    {wid: effective_weights[wid] for wid in winners_ids},
                    {wid: 0.0 for wid in winners_ids},
                    v_k_plus_1
                )

        winners_set = set(winners_ids)
        manip_cnt = 0
        for wid in active_workers_ids:
            if wid in winners_set:
                workers_dict[wid].notify_selected(payments.get(wid, 0.0))
                if getattr(workers_dict[wid], 'current_strategy', 'truthful') != 'truthful':
                    manip_cnt += 1
            else:
                workers_dict[wid].notify_rejected()
        self.manipulator_selection_history.append(manip_cnt)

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

                allow_spoof = not self.use_decoupled_learning
                q_tilde = workers_dict[wid].generate_feedback(
                    payments.get(wid, 0.0), eps_step, allow_spoof=allow_spoof
                )
                noisy_qs[wid] = q_tilde

                if self.use_decoupled_learning:
                    lr_aud = max(0.06, 1.0 / (self.epoch_privacy_counts[wid] + 5.0))
                    q_feed = q_tilde
                else:
                    lr_aud = 0.10
                    q_feed = q_tilde + 3.0 * max(0.0, 0.35 - bids[wid])

                w_floor = self.config.WEIGHT_FLOOR
                w_cap = self.config.WEIGHT_CAP
                new_w = (1.0 - lr_aud) * self.worker_weights[wid] + lr_aud * q_feed
                self.worker_weights[wid] = w_floor if new_w < w_floor else (w_cap if new_w > w_cap else float(new_w))

            if self.use_reputation:
                eta_R = getattr(self.config, 'REPUTATION_LEARNING_RATE', 0.15)
                eta_v = getattr(self.config, 'VARIANCE_LEARNING_RATE', 0.20)
                lam = getattr(self.config, 'STABILITY_PENALTY_LAMBDA', 2.0)

                q_clipped = [0.0 if v_q < 0.0 else (5.0 if v_q > 5.0 else v_q) for v_q in noisy_qs.values()]
                q_bar = max(sum(q_clipped) / len(q_clipped), 0.5)
                for wid, q_tilde in noisy_qs.items():
                    q_div = q_tilde / q_bar
                    q_rel = 0.0 if q_div < 0.0 else (1.5 if q_div > 1.5 else float(q_div))
                    old_mu = self.worker_mu[wid]
                    new_mu = (1.0 - eta_R) * old_mu + eta_R * q_rel
                    self.worker_mu[wid] = new_mu

                    if self.use_stability_reputation:
                        new_var = (1.0 - eta_v) * self.worker_var[wid] + eta_v * ((q_rel - old_mu) ** 2)
                        self.worker_var[wid] = new_var
                        v_excess = max(0.0, new_var - 0.10)
                        self.worker_reputations[wid] = new_mu - lam * math.sqrt(v_excess)
                    else:
                        self.worker_reputations[wid] = new_mu

        n_win = len(winners_ids)
        if n_win:
            win_err_sum = 0.0
            round_val = 0.0
            profit_sum = 0.0
            w_weights = self.worker_weights
            for wid in winners_ids:
                wk = workers_dict[wid]
                win_err_sum += abs(w_weights[wid] - wk.true_quality_norm)
                round_val += wk.true_utility - wk.true_cost
                profit_sum += payments.get(wid, 0.0) - wk.true_cost_norm
            self.estimation_error_history.append(win_err_sum / n_win)
            self.net_social_value_history.append(round_val)
            avg_profit = profit_sum / n_win
        else:
            self.estimation_error_history.append(0.0)
            self.net_social_value_history.append(0.0)
            avg_profit = 0.0
        self.runtime_history.append(t_sel + t_pay)
        self.comm_cost_history.append(c_sel + c_pay)
        self.worker_profit_history_agg.append(avg_profit)

        return winners_ids, payments

    def _record_empty_round(self):
        self.net_social_value_history.append(0.0)
        self.runtime_history.append(0.0)
        self.comm_cost_history.append(0.0)
        self.worker_profit_history_agg.append(0.0)
        self.estimation_error_history.append(0.0)
        self.manipulator_selection_history.append(0)
