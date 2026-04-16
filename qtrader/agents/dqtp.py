import numpy as np
from collections import deque
from datetime import datetime
import pickle
import math
from qtrader.agents.base import BaseAgent
from qtrader.rlflow.persistence import BasePersistenceProvider
from typing import Dict
import tensorflow as tf
from qtrader.agents.expreplay.buffer import PrioritizedReplayBuffer

to_dt = datetime.fromisoformat


class DQTPAgent(BaseAgent):
    ACTION_FLAT = "FLAT"
    ACTION_LONG = "LONG"

    ACTIONS = [
        ACTION_FLAT,
        ACTION_LONG,
    ]

    def __init__(
        self,
        name: str,
        pprovider: BasePersistenceProvider,
        expl_max=1,
        expl_min=0.01,
        expl_decay=0.9,  # exploration
        invest_pct=0.02,
        n_steps_warmup=1000,
        n_step_update=10,
        n_steps_checkpoint=1000,
        target_tau=0.001,
        exp_memory_size=365,
        exp_mini_batch_size=128,
        exp_weighting=0.4,
        exp_w_inc=0.0005,
        exp_alpha=0.8,  # retraining and exp replay
        model_lr=0.0001,
        model_layers=(32,),
        model_act_func="elu",  # model related
        rl_gamma=0.9,
        hold_cost_scale=0.085,
        hold_threshold_hours=72.0,
        exit_bonus_scale=5.0,
        edge_gain=0.0,
        drift_window_bars=0,
        action_cooldown_bars=0,
        commission_weight=1.0,
        bar_period_seconds=3600,
        regime_features=False,
        no_learn=False,
        no_full_state=True,
    ):
        super(DQTPAgent, self).__init__()

        self.name = name

        self.pprovider = pprovider
        assert isinstance(self.pprovider, BasePersistenceProvider)

        self.expl_min = expl_min
        self.expl_decay = expl_decay
        self.expl_rate = expl_max  # needs to be loaded and persisted

        self.invest_pct = invest_pct

        self.n_step_update = n_step_update
        self.n_steps_checkpoint = n_steps_checkpoint
        self.target_tau = target_tau
        self.n_steps_warmup = n_steps_warmup

        self.exp_memory_size = exp_memory_size
        self.exp_mini_batch_size = exp_mini_batch_size
        self.exp_weighting = exp_weighting  # needs to be loaded and persisted
        self.exp_w_inc = exp_w_inc
        self.exp_alpha = exp_alpha

        self.model_lr = model_lr
        self.model_layers = model_layers
        self.model_act_func = model_act_func

        self.rl_gamma = rl_gamma
        self.hold_cost_scale = hold_cost_scale
        self.hold_threshold_hours = float(hold_threshold_hours)
        self.exit_bonus_scale = exit_bonus_scale
        self.edge_gain = edge_gain
        self.drift_window_bars = int(drift_window_bars)
        self.action_cooldown_bars = action_cooldown_bars
        self.commission_weight = commission_weight
        self.bar_period_seconds = bar_period_seconds
        self.regime_features = regime_features

        self._drift_window = (
            deque(maxlen=self.drift_window_bars) if self.drift_window_bars > 0 else None
        )

        self.model_name = "QAgent-Model-{}.keras"
        self.model_online = None
        self.model_target = None

        self.load_model(src="online", dst="online")
        self.load_model(src="target", dst="target")

        self.n_steps = 0  # needs to be loaded and persisted
        self.n_updates = 0  # needs to be loaded and persisted
        self.n_checkpoints = 0  # needs to be loaded and persisted

        self.state_list = "QAgent-State"
        self.state_prefix = f"{self.state_list}"

        # replay buffer
        self.rb_prefix = "QAgent-ReplayBuffer.pkl"
        self.rb = PrioritizedReplayBuffer(
            capacity=self.exp_memory_size, alpha=self.exp_alpha, max_priority=1.0
        )

        self.no_learn = no_learn
        self.no_full_state = no_full_state

        self.td_tracker, self.td_rb_max_priority, self.td_tracker_n = 0, 0, 0
        self.loss_tracker, self.loss_tracker_n = 0.0, 0
        self.q_value_tracker, self.q_value_diff_tracker, self.q_value_tracker_n = 0.0, 0, 0
        self.reward_tracker, self.reward_tracker_n = 0.0, 0

        # -- Action distribution (per env-step, accumulated in act()) --
        self.action_flat_count = 0
        self.action_long_count = 0
        self.action_total = 0
        # Free-decision counters: only increment when FLAT was legal (pa[0] > 0),
        # so cooldown-masked forced-LONG bars don't pollute the balance signal.
        self.action_flat_count_free = 0
        self.action_long_count_free = 0
        self.action_total_free = 0

        # -- Per-action Q-values (per learn() batch) --
        self.q_flat_tracker = 0.0
        self.q_long_tracker = 0.0
        self.q_action_tracker_n = 0

        # -- Reward components (per replay-sample via _reward_active) --
        self.comm_tracker = 0.0
        self.hold_cost_tracker = 0.0
        self.phi_shaping_tracker = 0.0
        self.edge_reward_tracker = 0.0
        self.reward_component_n = 0

        # -- Per-action Φ split: drawdown-asymmetry detector (see Batch 6 §5) --
        self.phi_long_tracker = 0.0
        self.phi_long_n = 0
        self.phi_flat_tracker = 0.0
        self.phi_flat_n = 0

        # -- TD-clip saturation (learn()) --
        self.td_clip_count = 0
        self.td_clip_total = 0

        # -- Boltzmann exploration diagnostics (only populated by bdqtp) --
        self.boltz_argmax_count = 0
        self.boltz_sample_count = 0

    def load_config(self):
        try:
            c = self.pprovider.load_dict("QAgent-Params")
            self.expl_rate = c.get("expl_rate", self.expl_rate)
            self.n_steps = c.get("n_steps", 0)
            self.n_updates = c.get("n_updates", 0)
            self.n_checkpoints = c.get("n_checkpoints", 0)
            self.exp_weighting = c.get("exp_weighting", self.exp_weighting)

            path = self.pprovider.root_join(self.rb_prefix)
            with open(path, "rb") as f:
                self.rb = pickle.load(f)

        except Exception as e:
            print(f"FAILED TO LOAD CONFIG OR REPLAY BUFFER: {e}")

    def save_config(self):
        self.pprovider.persist_dict(
            name="QAgent-Params",
            obj={
                "expl_rate": self.expl_rate,
                "n_steps": self.n_steps,
                "n_updates": self.n_updates,
                "n_checkpoints": self.n_checkpoints,
                "exp_weighting": self.exp_weighting,
            },
        )
        path = self.pprovider.root_join(self.rb_prefix)
        path_tmp = f"{path}.tmp"
        
        try:
            with open(path_tmp, "wb") as f:
                pickle.dump(self.rb, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                import os
                os.fsync(f.fileno())
                
            import os
            os.replace(path_tmp, path)
        except Exception as e:
            print(f"FAILED TO SAVE REPLAY BUFFER: {e}")

    def _possible_actions(self, symbol: str, state: dict):
        pa = np.ones(len(self.ACTIONS))
        if getattr(self, "action_cooldown_bars", 0) > 0:
            pos = state["state_symbol"][symbol]["position"]
            if pos:
                trade = state["state_symbol"][symbol]["trade"]
                if trade:
                    cdt = to_dt(state["state_global"]["account"]["current_datetime"])
                    entry_dt = to_dt(trade[0]["datetime"])
                    bars_held = (cdt - entry_dt).total_seconds() / self.bar_period_seconds
                    if bars_held < self.action_cooldown_bars:
                        pa[0] = 0.0 # Disable FLAT
        return pa

    def _shape_action(self, a: dict, symbol: str, state: dict):
        account_value = state["state_global"]["account"]["value"]
        pos = state["state_symbol"][symbol]["position"]
        price = state["state_symbol"][symbol]["ohlcv"]["close"][-1]

        if a["action_private"] == self.ACTION_FLAT:
            if pos:
                a["action"] = "CLOSE_POSITION"
            else:
                a["action"] = "DO_NOTHING"

        elif a["action_private"] == self.ACTION_LONG:
            if pos:
                a["action"] = "DO_NOTHING"
            else:
                a["action"] = "BUY"
                a["type"] = "market"
                a["size"] = (account_value * self.invest_pct) / price

        return a

    def act(self, state: dict) -> Dict:
        symbols = state["state_global"]["symbols"]

        actions = {}
        for sy in symbols:
            pa = self._possible_actions(sy, state)

            # exploration or model agent prediction
            if self.model_online is None or (
                not self.no_learn and np.random.rand() < self.expl_rate
            ):
                exploration_bias = np.array([0.5, 0.5]) * pa
                exploration_bias /= exploration_bias.sum()
                ai = np.random.choice(len(self.ACTIONS), p=exploration_bias)
                a = self.ACTIONS[ai]
                actions[sy] = {
                    "action_private": a,
                    "method": "random",
                    "actions_possible": pa,
                    "action_index": ai,
                }

            else:
                # use model
                ex = self._generate_example(sy, state)
                ex = np.array([ex], dtype=np.float64)
                p = self.model_online.predict(ex, verbose=0)[0]

                p[pa == 0] = -np.inf
                ai = np.argmax(p)
                a = self.ACTIONS[ai]
                actions[sy] = {
                    "action_private": a,
                    "method": "model",
                    "actions_possible": pa,
                    "predictions": p,
                    "action_index": ai,
                }

        for sy in symbols:
            actions[sy] = self._shape_action(actions[sy], sy, state)
            self._track_action(actions[sy])

        return actions

    def _track_action(self, a: dict) -> None:
        """Increment the six action-distribution counters from a shaped action dict.

        `free_*` counters only increment when FLAT was legally available
        (i.e., not masked by the cooldown), so they reflect the voluntary
        policy balance without cooldown pollution.
        """
        ap = a.get("action_private")
        pa = a.get("actions_possible")
        flat_legal = pa is not None and pa[0] > 0
        if ap == self.ACTION_FLAT:
            self.action_flat_count += 1
            if flat_legal:
                self.action_flat_count_free += 1
        elif ap == self.ACTION_LONG:
            self.action_long_count += 1
            if flat_legal:
                self.action_long_count_free += 1
        self.action_total += 1
        if flat_legal:
            self.action_total_free += 1

    def feedback(self, state: dict, action: dict, reward: dict, state_future: dict) -> None:
        # find valid state for symbols
        symbols_valid = [
            sy
            for sy in state["state_global"]["symbols"]
            if sy in state_future["state_global"]["symbols"]
        ]

        if len(symbols_valid) == 0:
            return

        state["state_global"]["symbols"] = symbols_valid

        cdt = to_dt(state["state_global"]["account"]["current_datetime"])
        account_value = state["state_global"]["account"]["value"]
        position_notional = account_value * self.invest_pct

        # enrich reward with raw inputs needed by _reward_active
        for sy in state["state_global"]["symbols"]:
            reward[sy]["action_private"] = action[sy]["action_private"]

            pos_prev = state["state_symbol"][sy]["position"]
            pos_next = state_future["state_symbol"][sy]["position"]
            p_t_prev = 1.0 if pos_prev else 0.0

            # Market log-return: ln(close_future / close_current)
            price_current = state["state_symbol"][sy]["ohlcv"]["close"][-1]
            price_future = state_future["state_symbol"][sy]["ohlcv"]["close"][-1]
            mlr = float(np.log(price_future / price_current))
            reward[sy]["market_log_return"] = mlr

            # Rolling per-window drift (R4 fix): when drift_window_bars > 0,
            # subtract the trailing mean log-return instead of the global
            # empirical constant. Once the deque is warm (>= 24 samples),
            # use the rolling mean; otherwise fall back to _DRIFT_CORRECTION.
            if self._drift_window is not None:
                self._drift_window.append(mlr)
                if len(self._drift_window) >= 24:
                    reward[sy]["market_drift"] = float(np.mean(self._drift_window))
                else:
                    reward[sy]["market_drift"] = self._DRIFT_CORRECTION

            # Commission as fraction of position notional, recorded only on
            # bars where the position-indicator flips.
            p_t = 1.0 if action[sy]["action_private"] == self.ACTION_LONG else 0.0
            comm_frac = 0.0
            if abs(p_t - p_t_prev) > 0.5:
                trade_future = state_future["state_symbol"][sy]["trade"]
                if trade_future:
                    last_order = trade_future[-1]
                    comm_frac = last_order.get("comm", 0.0) / (position_notional + 1e-8)
            reward[sy]["comm_frac"] = comm_frac

            # Hold duration in hours (for duration-based holding cost)
            trade_history = state["state_symbol"][sy]["trade"]
            reward[sy]["hold_hours"] = self._compute_hold_hours(
                pos_prev, trade_history, cdt
            )

            # Raw inputs for potential-based shaping — the γ·Φ(s') − Φ(s)
            # combination is computed in _reward_active so all reward math
            # lives in one place.
            reward[sy]["upnl_pct_prev"] = self._compute_upnl_pct(pos_prev)
            reward[sy]["upnl_pct_next"] = self._compute_upnl_pct(pos_next)

        # update state
        state["reward"] = reward
        state["state_future"] = state_future

        # persist updated state
        if not self.no_full_state:
            dt = to_dt(state["state_global"]["account"]["current_datetime"]).strftime(
                "%Y%m%d%H%M"
            )
            state_name = f"{self.state_prefix}-{self.name}-{dt}"
            self.pprovider.persist_dict(name=state_name, obj=state)

        # generate example and save state to replay buffer
        if not self.no_learn:
            state_computed = self._generate_examples_from_state(state)
            for s in state_computed:
                self.rb.add(s)

    def ready_to_learn(self, state: dict) -> bool:
        if self.no_learn:
            return False

        run_learn = False

        if (
            self.n_steps > self.n_steps_warmup
            and self.rb.size >= self.exp_mini_batch_size
            and self.n_steps % self.n_step_update == 0
        ):
            self.exp_weighting = min(1.0, self.exp_weighting + self.exp_w_inc)
            self.n_updates += 1
            run_learn = True
            self.copy_weights_to_target()

        if self.n_updates > 0 and self.n_steps % self.n_steps_checkpoint == 0:
            self.expl_rate = max(self.expl_min, self.expl_rate * self.expl_decay)
            self.n_checkpoints += 1
            self.save_model(online=True)
            self.save_model(online=False)

        self.n_steps += 1

        return run_learn

    # Lookback indices: 1h, 24h (1 day), 72h (3 days) on 1H bars
    _LOOKBACKS = [1, 24, 72]

    # PnL trajectory lookbacks (1h, 4h, 12h) — only active when hold_bars >= lookback
    _PNL_LOOKBACKS = [1, 4, 12]

    # Bridge Bands state keys (micro → daily → weekly)
    _BB_KEYS = ["bridge_bnds_micro", "bridge_bnds_daily", "bridge_bnds_weekly"]

    # MACD state keys (micro → daily → weekly)
    _MACD_KEYS = ["macd_6_13_4", "macd_24_72_24", "macd_112_240_48"]

    # Trend Maturity state key
    _TM_KEY = "trend_maturity"
    _TM_FEATURES = [
        "tm_direction", "tm_exhaustion", "tm_bull_waves", "tm_bear_waves",
        "tm_extending", "tm_retrace_depth", "tm_impulse_ratio",
        "tm_dir_bias", "tm_efficiency",
    ]

    _REGIME_KEY = "regime_features"
    _REGIME_FEATURES = ["vr_12", "vr_48", "sacf_24", "sacf_72"]

    def _generate_example(self, symbol: str, state: dict) -> list:
        ex = []

        cdt = to_dt(state["state_global"]["account"]["current_datetime"])
        account_value = state["state_global"]["account"]["value"]

        sym_state = state["state_symbol"][symbol]
        pos = sym_state["position"]
        trade = sym_state["trade"]
        ohlcv = sym_state["ohlcv"]
        price = ohlcv["close"][-1]

        closes = ohlcv["close"]
        cs_open = ohlcv["open"][-1]
        cs_high = ohlcv["high"][-1]
        cs_low = ohlcv["low"][-1]

        # ── TIME (2 features) ──
        week_pos = cdt.weekday() + cdt.hour / 24.0
        ex.append(math.cos(math.pi * week_pos / 3))
        ex.append(math.sin(math.pi * week_pos / 3))

        # ── POSITION (6 features) ──
        ex.append(0.0 if not pos else float(np.sign(pos["size"])))

        if not pos:
            ex.append(0.0)
        else:
            cost_basis = pos["value"] - pos["profit"]
            return_on_position = pos["profit"] / (cost_basis + 1e-8)
            ex.append(
                math.copysign(1.0, return_on_position)
                * math.log1p(100 * abs(return_on_position))
            )

        # Hold duration normalized (0=flat, 1.0=hold cost threshold, max 5.0)
        hold_hours = self._compute_hold_hours(pos, trade, cdt)
        ex.append(min(hold_hours, 360.0) / 72.0 if (pos and trade) else 0.0)

        # PnL trajectory at [1, 4, 12] bar lookbacks (relative to entry price)
        if pos and trade:
            entry_price = trade[0]["price"]
            hold_bars = hold_hours  # 1H bars, so hold_hours == hold_bars
            for i in self._PNL_LOOKBACKS:
                if hold_bars >= i:
                    ratio = closes[-i] / (entry_price + 1e-8)
                    ex.append(math.log(max(ratio, 1e-8)) * 100)
                else:
                    ex.append(0.0)
        else:
            for _ in self._PNL_LOOKBACKS:
                ex.append(0.0)

        # ── VOL-NORMALIZED OHLC (3 features) ──
        bb_micro = sym_state["bridge_bnds_micro"]
        vol = abs(bb_micro["bridge_bands_width"][-1]) + 1e-8
        ex.append((1.0 - cs_open / price) / vol)
        ex.append((1.0 - cs_high / price) / vol)
        ex.append((1.0 - cs_low / price) / vol)

        # ── CANDLE BODY RATIO (1 feature) ──
        full_range = cs_high - cs_low + 1e-8
        ex.append(abs(price - cs_open) / full_range)

        # ── LOG-RETURNS (3 features) ──
        for i in self._LOOKBACKS:
            ex.append(math.log(closes[-1] / (closes[-1 - i] + 1e-8)) * 100)

        # ── RELATIVE VOLUME (3 features) ──
        volumes = ohlcv["volume"]
        vol_mean = np.mean(volumes[-self._LOOKBACKS[-1]:]) + 1e-8
        for i in self._LOOKBACKS:
            ex.append(math.log1p(volumes[-i] / vol_mean))

        # ── BRIDGE BANDS × 3 scales (9 features each = 27 total) ──
        for bb_key in self._BB_KEYS:
            bb = sym_state[bb_key]
            bb_w = bb["bridge_bands_width"]
            bb_pos = bb["bridge_bands_pos"]
            bb_hexp = bb["hurst_exp"]
            for i in self._LOOKBACKS:
                ex.append(bb_w[-i])
                ex.append(bb_pos[-i])
                ex.append(bb_hexp[-i])

        # ── MACD × 3 scales (6 features each = 18 total) ──
        for macd_key in self._MACD_KEYS:
            macd = sym_state[macd_key]
            m_macd = macd["macd"]
            m_hist = macd["macd_hist"]
            for i in self._LOOKBACKS:
                ex.append(m_macd[-i])
                ex.append(m_hist[-i])

        # ── TREND MATURITY (9 features, current bar only) ──
        tm = sym_state[self._TM_KEY]
        for feat in self._TM_FEATURES:
            ex.append(tm[feat][-1])

        # ── REGIME FEATURES (4 features, current bar only, optional) ──
        if self.regime_features:
            rf = sym_state[self._REGIME_KEY]
            for feat in self._REGIME_FEATURES:
                ex.append(rf[feat][-1])

        return ex

    _REWARD_SCALE = 75.0  # targets ~93% of rewards in [-1, 1] for BTC 1H
    _R_BAR = 0.59  # sigma_1h × REWARD_SCALE — the per-bar noise floor
    _HOLD_THRESHOLD_HOURS = 72.0  # 3 days free hold, then cost ramps
    _HOLD_COST_POWER = 1.5  # power-law ramp after threshold
    _TRADE_PNL_REF = 0.01  # median |upnl_pct| for tanh normalization (1H BTC scale)
    _DRIFT_CORRECTION = 5.94e-5  # empirical hourly mean log-ret on BTCUSD 2016-2023 (cross-verified across hour/daily/minute Coinbase data)

    def _compute_hold_hours(self, pos, trade, cdt: datetime) -> float:
        """Hours since the current trade's opening order; 0 when flat."""
        if pos and trade:
            trade_start_dt = to_dt(trade[0]["datetime"])
            return abs((cdt - trade_start_dt).total_seconds()) / 3600.0
        return 0.0

    def _compute_upnl_pct(self, pos) -> float:
        """Unrealized PnL as a fraction of cost basis; 0 when flat."""
        if not pos:
            return 0.0
        cost_basis = pos["value"] - pos["profit"]
        if abs(cost_basis) < 1e-8:
            return 0.0
        return pos["profit"] / cost_basis

    def _compute_phi(self, upnl_pct: float) -> float:
        """Potential Φ(s) for Ng/Harada/Russell (1999) shaping.

        Φ(s) = exit_bonus_scale · R_BAR · tanh(upnl_pct / TRADE_PNL_REF),
        bounded by |Φ| ≤ exit_bonus_scale · R_BAR. A flat position is
        passed as upnl_pct=0.0 and collapses to Φ=0 via tanh(0)=0.
        """
        return self.exit_bonus_scale * self._R_BAR * math.tanh(upnl_pct / self._TRADE_PNL_REF)

    def _generate_reward(self, rewards):
        """Active trader reward: symmetric baseline + hold cost + potential-based shaping."""
        return np.array([self._reward_active(re) for re in rewards])

    def _reward_active(self, re):
        """Symmetric baseline reward with potential-based shaping + asymmetric edge.

        LONG: +0.5·market_return − hold_cost − trade_cost/2 + F_t + edge_gain·max(market_return, 0)
        FLAT: −0.5·market_return − trade_cost/2 + F_t
        where F_t = γ·Φ(s') − Φ(s), Φ(s) = exit_bonus_scale·R_BAR·tanh(upnl_pct/ref),
        and the edge term breaks Ng-1999 policy invariance on purpose: it gives
        LONG a strictly positive expectation on up-bars (and zero on down-bars),
        which is the asymmetric signal the policy-invariant Φ alone cannot provide.
        """
        p_t = 1.0 if re["action_private"] == self.ACTION_LONG else 0.0

        # Rolling per-window drift if enabled, else use global empirical constant.
        drift = re.get("market_drift", self._DRIFT_CORRECTION)
        market_return = np.clip(
            (re.get("market_log_return", 0.0) - drift) * self._REWARD_SCALE,
            -1.0,
            1.0,
        )

        trade_cost = re.get("comm_frac", 0.0) * self._REWARD_SCALE * 0.5 * self.commission_weight

        # Hold cost. At threshold=0 the formula collapses to a per-sample
        # scale·R̄·(hours/24)^1.5 that bites from bar 1 of a hold.
        hold_hours = re.get("hold_hours", 0.0)
        hold_cost = 0.0
        if self.hold_cost_scale > 0 and hold_hours > self.hold_threshold_hours:
            excess_days = (hold_hours - self.hold_threshold_hours) / 24.0
            hold_cost = self.hold_cost_scale * self._R_BAR * excess_days ** self._HOLD_COST_POWER

        phi_curr = self._compute_phi(re.get("upnl_pct_prev", 0.0))
        phi_next = self._compute_phi(re.get("upnl_pct_next", 0.0))
        phi_shaping = self.rl_gamma * phi_next - phi_curr

        R_market = (p_t - 0.5) * market_return

        # Asymmetric edge reward: credits LONG only on up-bars. Its expectation
        # over a symmetric market_return is edge_gain · σ/√(2π), giving LONG
        # a positive action-conditional signal that breaks the Q-indifference
        # observed under pure potential-based shaping.
        edge_reward = self.edge_gain * p_t * max(float(market_return), 0.0)

        self.comm_tracker += float(trade_cost)
        self.hold_cost_tracker += float(p_t * hold_cost)
        self.phi_shaping_tracker += float(phi_shaping)
        self.edge_reward_tracker += float(edge_reward)
        self.reward_component_n += 1

        # Per-action Φ: detects drawdown-asymmetry (LONG eats ΔΦ<0 on down-bars
        # while FLAT sees Φ=0). Tracks phi_shaping separately for each action.
        if p_t > 0.5:
            self.phi_long_tracker += float(phi_shaping)
            self.phi_long_n += 1
        else:
            self.phi_flat_tracker += float(phi_shaping)
            self.phi_flat_n += 1

        return R_market - p_t * hold_cost - trade_cost + phi_shaping + edge_reward

    def _generate_examples_from_state(self, state: dict) -> list:
        state_future = state["state_future"]

        state_computed = []
        for sy in state["state_global"]["symbols"]:
            ex = self._generate_example(sy, state)
            ex_future = self._generate_example(sy, state_future)
            reward = state["reward"][sy]
            action = state["action"][sy]
            action_future = state_future["action"][sy]

            state_computed.append((sy, ex, ex_future, reward, action, action_future))

        return state_computed

    def learn(self) -> None:
        states, weights, indexes = self.rb.sample(
            self.exp_mini_batch_size, beta=self.exp_weighting
        )

        columns = len(states[0][1])
        r = len(states)
        examples_all = np.zeros((r * 2, columns), dtype=np.float64)
        examples_all[:r] = [s[1] for s in states]
        examples_all[r:] = [s[2] for s in states]
        reward = self._generate_reward([s[3] for s in states])

        self.reward_tracker += reward.mean()
        self.reward_tracker_n += 1

        if self.model_online is None:
            self.model_online = self._create_model(
                input_size=columns,
                output_size=len(self.ACTIONS),
            )
            self.copy_weights_to_target()

        model_online = self.model_online
        model_target = self.model_target

        q_values_all = model_online.predict(examples_all, verbose=0, batch_size=1024)
        q_values = q_values_all[:r]
        q_values_future = q_values_all[r:]

        X = examples_all[:r]
        pa = np.array([s[5]["actions_possible"] for s in states], dtype=np.int64)
        a_index = 1 == np.array(
            [
                np.bincount([s[4]["action_index"]], minlength=len(self.ACTIONS))
                for s in states
            ],
            dtype=np.int64,
        )
        rws = np.arange(r)

        q = q_values
        q_a = q[a_index]

        # Track mean Q-value across the batch
        self.q_value_tracker += q_values.mean()
        self.q_value_diff_tracker += np.ptp(q_values, axis=1).mean()
        self.q_value_tracker_n += 1

        # Per-action Q split (FLAT=idx 0, LONG=idx 1).
        self.q_flat_tracker += float(q_values[:, 0].mean())
        self.q_long_tracker += float(q_values[:, 1].mean())
        self.q_action_tracker_n += 1
        q_values_future[pa == 0] = -np.inf
        q_f_action_index = np.argmax(q_values_future, axis=1)

        q_values_future_t = model_target.predict(
            examples_all[r:], verbose=0, batch_size=1024
        )
        q_t_t = q_values_future_t[rws, q_f_action_index]
        q_a_t_raw = reward + self.rl_gamma * q_t_t
        # Tight clip to prevent runaway Q-divergence. Realistic Q ≈ ±0.3;
        # 10.0 is permissive but catches divergence early.
        q_a_t = np.clip(q_a_t_raw, -10.0, 10.0)
        self.td_clip_count += int((q_a_t_raw != q_a_t).sum())
        self.td_clip_total += int(q_a_t_raw.size)

        tds = np.clip(np.abs(q_a_t - q_a), 0.0, 5.0) + 1e-6
        q[a_index] = q_a_t
        y = q

        self.rb.update_priorities(indexes, tds)

        try:
            history = model_online.fit(
                x=X,
                y=y,
                batch_size=self.exp_mini_batch_size,
                epochs=1,
                sample_weight=weights,
                shuffle=False,
                verbose=0,
            )

            # Track Keras training loss
            if history and history.history.get("loss"):
                self.loss_tracker += history.history["loss"][-1]
                self.loss_tracker_n += 1

        except Exception as e:
            print(f"EXCEPTION model_online.fit: {e}")

        self.td_tracker += tds.mean()
        self.td_rb_max_priority += self.rb.max_priority
        self.td_tracker_n += 1

    def _create_model(self, input_size: int, output_size: int):
        ki = tf.keras.initializers.GlorotUniform(seed=42)

        layers = [
            tf.keras.Input(shape=(input_size,)),
            tf.keras.layers.LayerNormalization()
        ]
        for l in self.model_layers:
            layers.append(
                tf.keras.layers.Dense(
                    l,
                    activation=self.model_act_func,
                    kernel_initializer=ki,
                )
            )

        layers.append(tf.keras.layers.Dense(output_size, activation="linear"))

        m = tf.keras.Sequential(layers)
        m.compile(
            loss=tf.keras.losses.Huber(delta=3.0),
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.model_lr,
                clipnorm=1.0,
            ),
        )

        return m

    def load_model(self, src, dst):
        path = self.pprovider.root_join(self.model_name.format(src.capitalize()))

        try:
            if dst == "online":
                self.model_online = tf.keras.models.load_model(path)

            if dst == "target":
                self.model_target = tf.keras.models.load_model(path)

        except Exception as e:
            if dst == "online":
                self.model_online = None

            if dst == "target":
                self.model_target = None

            print(f"NO MODEL FOUND TO LOAD: {e}")

    def save_model(self, prefix="", online=True):
        model = self.model_online if online else self.model_target
        if model is None:
            return

        tag = "Online" if online else "Target"
        tf.keras.models.save_model(
            model,
            self.pprovider.root_join(prefix + self.model_name.format(tag)),
        )

    def copy_weights_to_target(self):
        """Soft-update target model weights via Polyak averaging."""
        if self.model_online is None:
            return
        if self.model_target is None:
            self.model_target = self._create_model(
                input_size=self.model_online.input_shape[1],
                output_size=self.model_online.output_shape[1],
            )
            self.model_target.set_weights(self.model_online.get_weights())
            return
        tau = self.target_tau
        updated = [
            tau * w_online + (1 - tau) * w_target
            for w_online, w_target in zip(
                self.model_online.get_weights(),
                self.model_target.get_weights(),
            )
        ]
        self.model_target.set_weights(updated)
