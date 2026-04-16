
# region Imports
from QuantConnect.Indicators import RollingWindow
from AlgorithmImports import (
    AccountType,
    BrokerageName,
    FillGroupingMethod,
    FillMatchingMethod,
    QCAlgorithm,
    Resolution,
    Slice,
    TradeBuilder,
    TradeBarConsolidator,
    TradeBar,
)
from QuantConnect.Orders.Fills import LatestPriceFillModel

import json
import random
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime, timedelta
from qtrader.rlflow.persistence import (
    BasePersistenceProvider,
    NoPersistenceProvider,
    DiskIndexPersistenceProvider,
    LeanDiskIndexPersistenceProvider
)
from qtrader.environments.base import BaseMarketEnv
from qtrader.environments.lean import LeanMarketEnv
from qtrader.agents.base import RandomAgent

from qtrader.agents.dqtp import DQTPAgent
from qtrader.agents.bdqtp import BoltzmannDQTPAgent

from qtrader.rlflow.state import StateProviderTask, StateAggregatorTask
from qtrader.rlflow.action import ActTask
from qtrader.rlflow.feedback import FeedbackTask

from qtrader.stateproviders.basic import (
    AccountInfoStateProvider,
    PositionSymbolStateProvider,
    TradeSymbolStateProvider,
    OHLCVSymbolStateProvider,
)
from qtrader.stateproviders.indicators import (
    BridgeBandsSymbolStateProvider,
    MACDSymbolStateProvider,
    TrendMaturitySymbolStateProvider,
    RegimeFeaturesSymbolStateProvider,
)

# endregion


class QTraderAlgorithm(QCAlgorithm):

    BAR_PERIOD = timedelta(hours=1)

    def _load_run_params(self):
        params = {}
        try:
            params_path = self.object_store.get_file_path(f"{self.name}/params.json")
            with open(params_path, "rb") as f:
                params = json.load(f)

        except:
            pass
        finally:
            return params

    def _create_agent(self, name, pprovider, params):
        model_n_layers = int(params.get("model_n_layers", 2))
        model_fl_size = int(params.get("model_fl_size", 128))
        model_shape = params.get("model_shape", "flat")

        agent_class = params.get("agent_class", "boltzmann")
        # Boltzmann uses τ ∈ [expl_min, expl_max]; ε-greedy uses
        # exploration-rate ∈ [expl_min, expl_max] with very different scales.
        if agent_class == "epsilon_greedy":
            AgentCls = DQTPAgent
            default_expl_max = 1.0
            default_expl_min = 0.03
        else:
            AgentCls = BoltzmannDQTPAgent
            default_expl_max = 3.0
            default_expl_min = 0.3

        common_kwargs = dict(
            name=name,
            pprovider=pprovider,
            expl_max=float(params.get("expl_max", default_expl_max)),
            expl_min=float(params.get("expl_min", default_expl_min)),
            expl_decay=float(params.get("expl_decay", 0.9995)),
            invest_pct=float(params.get("invest_pct", 0.05)),
            n_steps_warmup=int(params.get("n_steps_warmup", 1024)),
            n_step_update=int(params.get("n_step_update", 4)),
            n_steps_checkpoint=int(params.get("n_steps_checkpoint", 5000)),
            exp_memory_size=int(params.get("exp_memory_size", 365 * 100_000)),
            exp_mini_batch_size=int(params.get("exp_mini_batch_size", 32)),
            exp_weighting=float(params.get("exp_weighting", 0.4)),
            exp_w_inc=float(params.get("exp_w_inc", 0.00005)),
            exp_alpha=float(params.get("exp_alpha", 0.8)),
            model_lr=float(params.get("model_lr", 1e-4)),
            model_layers=[
                (
                    int(model_fl_size / np.power(2, i))
                    if model_shape == "cone"
                    else model_fl_size
                )
                for i in range(model_n_layers)
            ],  # model related
            rl_gamma=float(params.get("rl_gamma", 0.9)),
            target_tau=float(params.get("target_tau", 0.001)),
            hold_cost_scale=float(params.get("hold_cost_scale", 0.085)),
            hold_threshold_hours=float(params.get("hold_threshold_hours", 72.0)),
            exit_bonus_scale=float(params.get("exit_bonus_scale", 5.0)),
            edge_gain=float(params.get("edge_gain", 0.0)),
            drift_window_bars=int(params.get("drift_window_bars", 0)),
            action_cooldown_bars=int(params.get("action_cooldown_bars", 0)),
            commission_weight=float(params.get("commission_weight", 1.0)),
            bar_period_seconds=int(self.BAR_PERIOD.total_seconds()),
            regime_features=str(params.get("regime_features", "false")).lower() in ("true", "1", "yes"),
        )
        if AgentCls is BoltzmannDQTPAgent:
            common_kwargs["boltz_uniform_floor"] = float(
                params.get("boltz_uniform_floor", 0.05)
            )

        agent = AgentCls(**common_kwargs)
        return agent

    def initialize(self):
        run_params = self._load_run_params()
        base_name = self.name.split("/")[0]
        self.debug(run_params)

        seed_value = run_params.get("seed", 42)
        random.seed(seed_value)
        np.random.seed(seed_value)
        tf.random.set_seed(seed_value)

        run_type = "LIVE" if self.live_mode else run_params.get("run_type", "TRAIN")
        date_start = datetime.fromisoformat(run_params.get("date_start", "2018-04-05"))
        date_end = datetime.fromisoformat(run_params.get("date_end", "2018-04-06"))

        self.set_start_date(date_start.year, date_start.month, date_start.day)
        self.set_end_date(date_end.year, date_end.month, date_end.day)

        self.set_account_currency("USD")
        self.set_cash(1000)  # Set Strategy Cash

        self.set_brokerage_model(BrokerageName.COINBASE, AccountType.CASH)
        self.set_trade_builder(
            TradeBuilder(FillGroupingMethod.FLAT_TO_FLAT, FillMatchingMethod.FIFO)
        )

        self.exchange = self.add_crypto("BTCUSD", Resolution.MINUTE)
        self.exchange.set_fill_model(LatestPriceFillModel())
        self.symbol = self.exchange.symbol
        self.set_time_zone(self.exchange.exchange.time_zone)

        # Create rolling window for the maximum lookback (approx 58 days of 1H bars)
        self.history_window = RollingWindow[TradeBar](1400)

        # Consolidator: 1-min → BAR_PERIOD bars
        self._consolidator = TradeBarConsolidator(self.BAR_PERIOD)
        self._consolidator.data_consolidated += lambda sender, bar: self.history_window.add(bar)

        # -- WARMUP --
        # Fetch minute bars and push them through the consolidator
        self.debug("Warming up consolidator...")
        history_bars = self.history[TradeBar](self.symbol, timedelta(days=60), Resolution.MINUTE)
        for bar in history_bars:
            self._consolidator.update(bar)
        self.debug(f"Warmup complete. Window size: {self.history_window.count}")

        # Now that memory is warmed up, attach RL logic and register with Lean
        self._consolidator.data_consolidated += self._on_consolidated_bar
        self.subscription_manager.add_consolidator(self.symbol, self._consolidator)

        # persistance
        golden_cache_dir = Path(self.object_store.get_file_path("cache")).resolve()
        has_cache = golden_cache_dir.exists()

        if run_type == "WARMUP":
            self.debug(f"{run_type}: Using isolated lean store to avoid Docker volume SQLite concurrency.")
            self.pprovider = LeanDiskIndexPersistenceProvider(prefix=base_name, lean_obj_store=self.object_store)
        else:
            cache_prov = DiskIndexPersistenceProvider(str(golden_cache_dir)) if run_type in ("TRAIN", "EVAL") and has_cache else None
            msg = f"read-through cache from {golden_cache_dir}" if cache_prov else "isolated lean store"
            self.debug(f"{run_type}: Using {msg}")
            self.pprovider = LeanDiskIndexPersistenceProvider(
                prefix=base_name, lean_obj_store=self.object_store, cache_provider=cache_prov
            )
            
        assert isinstance(self.pprovider, BasePersistenceProvider)

        # market env
        self.menv = LeanMarketEnv(
            qcl=self, pprovider=self.pprovider,
            bar_period=self.BAR_PERIOD,
            verbose=(run_type == "LIVE"),
        )
        assert isinstance(self.menv, BaseMarketEnv)

        self.p_run_type = run_type
        hp = run_params.get("hyperparams", {})
        self.p_regime_features = str(hp.get("regime_features", "false")).lower() in ("true", "1", "yes")

        # region Agent (skip for WARMUP — no agent needed)

        if run_type == "WARMUP":
            self.agent = None
        else:
            agent = self._create_agent(
                base_name, self.pprovider, run_params.get("hyperparams", {})
            )
            assert isinstance(agent, DQTPAgent)
            agent.no_learn = True if run_type in ("EVAL", "LIVE") else False
            agent.no_full_state = False if run_type == "LIVE" else True
            agent.load_config()
            self.agent = agent

        # endregion

        # region State providers

        self.task_sp_acc_info = StateProviderTask(
            self.menv, self.pprovider, AccountInfoStateProvider, name="AccountInfo"
        )
        self.task_ssp_position = StateProviderTask(
            self.menv,
            self.pprovider,
            PositionSymbolStateProvider,
            name="PositionSymbol",
        )
        self.task_ssp_trade = StateProviderTask(
            self.menv, self.pprovider, TradeSymbolStateProvider, name="TradeSymbol"
        )
        self.task_ssp_ohlcv = StateProviderTask(
            self.menv,
            self.pprovider,
            OHLCVSymbolStateProvider,
            params={"days_ago": 4, "cache_truncate": 73},
            name="OHLCVSymbol",
            allow_cache=True,
        )

        # -- Bridge Bands: micro (12h entry timing) --
        self.task_ssp_bb_micro = StateProviderTask(
            self.menv,
            self.pprovider,
            BridgeBandsSymbolStateProvider,
            params={"days_ago": 4, "bridge_range_length": 12,
                    "bollinger_bands_length": 12, "hurst_exp_length": 12,
                    "state_key": "bridge_bnds_micro", "cache_truncate": 73},
            name="BBMicro",
            allow_cache=True,
        )
        # -- Bridge Bands: daily (4-day hold regime) --
        self.task_ssp_bb_daily = StateProviderTask(
            self.menv,
            self.pprovider,
            BridgeBandsSymbolStateProvider,
            params={"days_ago": 10, "bridge_range_length": 96,
                    "bollinger_bands_length": 96, "hurst_exp_length": 96,
                    "state_key": "bridge_bnds_daily", "cache_truncate": 73},
            name="BBDaily",
            allow_cache=True,
        )
        # -- Bridge Bands: weekly (14-day trend regime) --
        self.task_ssp_bb_weekly = StateProviderTask(
            self.menv,
            self.pprovider,
            BridgeBandsSymbolStateProvider,
            params={"days_ago": 30, "bridge_range_length": 336,
                    "bollinger_bands_length": 336, "hurst_exp_length": 336,
                    "state_key": "bridge_bnds_weekly", "cache_truncate": 73},
            name="BBWeekly",
            allow_cache=True,
        )

        # -- MACD: micro (12h momentum) --
        self.task_ssp_macd_micro = StateProviderTask(
            self.menv,
            self.pprovider,
            MACDSymbolStateProvider,
            params={
                "days_ago": 4,
                "ema_short_length": 6,
                "ema_long_length": 13,
                "signal_length": 4,
                "cache_truncate": 73,
            },
            name="MACDMicro",
            allow_cache=True,
        )
        # -- MACD: daily (3-day swing momentum) --
        self.task_ssp_macd_daily = StateProviderTask(
            self.menv,
            self.pprovider,
            MACDSymbolStateProvider,
            params={
                "days_ago": 10,
                "ema_short_length": 24,
                "ema_long_length": 72,
                "signal_length": 24,
                "cache_truncate": 73,
            },
            name="MACDDaily",
            allow_cache=True,
        )
        # -- MACD: weekly (14-day macro momentum) --
        self.task_ssp_macd_weekly = StateProviderTask(
            self.menv,
            self.pprovider,
            MACDSymbolStateProvider,
            params={
                "days_ago": 30,
                "ema_short_length": 112,
                "ema_long_length": 240,
                "signal_length": 48,
                "cache_truncate": 73,
            },
            name="MACDWeekly",
            allow_cache=True,
        )

        # -- Trend Maturity (7-bar swing structure, tuned for ~3-day trades) --
        self.task_ssp_trend_maturity = StateProviderTask(
            self.menv,
            self.pprovider,
            TrendMaturitySymbolStateProvider,
            params={"days_ago": 10, "swing_order": 7, "lookback": 120,
                    "state_key": "trend_maturity", "cache_truncate": 73},
            name="TrendMaturity",
            allow_cache=True,
        )

        # -- Regime Features (VR + sign-ACF, optional) --
        self.task_ssp_regime = None
        if self.p_regime_features:
            self.task_ssp_regime = StateProviderTask(
                self.menv,
                self.pprovider,
                RegimeFeaturesSymbolStateProvider,
                params={"days_ago": 14, "state_key": "regime_features",
                        "cache_truncate": 73},
                name="RegimeFeatures",
                allow_cache=True,
            )

        self.task_state_agg = StateAggregatorTask(self.menv, self.pprovider)

        # endregion

        # region Action & Feedback (skip for WARMUP)

        if run_type != "WARMUP":
            self.task_act = ActTask(self.menv, self.pprovider, agent=self.agent)
            self.task_feedback = FeedbackTask(self.menv, self.pprovider, agent=self.agent)

        # endregion

        self.p_symbols = [self.symbol.value]
        self.p_state_prev = None
        self.p_cache_enabled = True

    def on_data(self, data: Slice):
        """Minute-level tick handler — all logic lives in _on_consolidated_bar."""
        pass

    def _on_consolidated_bar(self, sender, bar):
        """Fires every BAR_PERIOD with a consolidated TradeBar."""
        cur_date = self.menv.get_current_market_datetime()
        self.menv.log(f"BAR: {cur_date}")
        if cur_date + self.BAR_PERIOD >= self.end_date:  # last bar, close all
            if self.p_run_type != "WARMUP":
                for sy in self.p_symbols:
                    self.menv.execute_close_position(sy)

            return

        # region Create state (runs for ALL modes including WARMUP)

        rslt_task_sp_acc_info = self.task_sp_acc_info.run(
            cache_enabled=self.p_cache_enabled
        )

        rslt_task_ssp_position = [
            self.task_ssp_position.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_trade = [
            self.task_ssp_trade.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_ohlcv = [
            self.task_ssp_ohlcv.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_bb_micro = [
            self.task_ssp_bb_micro.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_bb_daily = [
            self.task_ssp_bb_daily.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_bb_weekly = [
            self.task_ssp_bb_weekly.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_macd_micro = [
            self.task_ssp_macd_micro.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_macd_daily = [
            self.task_ssp_macd_daily.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_macd_weekly = [
            self.task_ssp_macd_weekly.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]
        rslt_task_ssp_trend_maturity = [
            self.task_ssp_trend_maturity.run(symbol=sy, cache_enabled=self.p_cache_enabled)
            for sy in self.p_symbols
        ]

        sym_states = [
            rslt_task_ssp_position,
            rslt_task_ssp_trade,
            rslt_task_ssp_ohlcv,
            rslt_task_ssp_bb_micro,
            rslt_task_ssp_bb_daily,
            rslt_task_ssp_bb_weekly,
            rslt_task_ssp_macd_micro,
            rslt_task_ssp_macd_daily,
            rslt_task_ssp_macd_weekly,
            rslt_task_ssp_trend_maturity,
        ]
        if self.task_ssp_regime is not None:
            rslt_task_ssp_regime = [
                self.task_ssp_regime.run(symbol=sy, cache_enabled=self.p_cache_enabled)
                for sy in self.p_symbols
            ]
            sym_states.append(rslt_task_ssp_regime)

        state = self.task_state_agg.run(
            symbols=self.p_symbols,
            states_global=[rslt_task_sp_acc_info],
            states_symbol=sym_states,
        )

        # endregion

        # WARMUP mode: only compute state (already cached above), skip agent
        if self.p_run_type == "WARMUP":
            return

        # region Create action

        actions, state = self.task_act.run(state)
        self.menv.log(
            "\n".join(
                [
                    f"{s}: {[round(p, 2) for p in v['predictions'].tolist()]}"
                    for s, v in actions.items()
                    if "predictions" in v
                ]
            )
        )

        # endregion

        self.task_feedback.run(self.p_state_prev, state)
        self.menv.log(
            f"\tMODEL STATS: N_STEP: {self.agent.n_steps} / N_UPDATES: {self.agent.n_updates} / N_CHECKPOINTS: {self.agent.n_checkpoints}"
        )
        self.menv.log(
            f"\tMODEL STATS: EXPL_RATE: {self.agent.expl_rate} / EXP_W: {self.agent.exp_weighting}"
        )

        if self.agent.ready_to_learn(state):
            self.agent.learn()

        self.p_state_prev = state

    def on_order_event(self, order_event):
        self.debug("{} {}".format(self.time, order_event.to_string()))

    def on_end_of_algorithm(self):
        if self.agent and not self.agent.no_learn:
            self.agent.save_config()
            self.agent.save_model(online=True)
            self.agent.save_model(online=False)

        self.pprovider.close()

        # Clear keras session to avoid pythonnet hangs on exit
        import gc
        tf.keras.backend.clear_session()
        gc.collect()

        if self.p_run_type == "WARMUP":
            return

        agent = self.agent

        # -- DQN convergence metrics --
        if hasattr(agent, "td_tracker_n") and agent.td_tracker_n > 0:
            self.set_summary_statistic(
                "mean_td_error", agent.td_tracker / agent.td_tracker_n
            )

        # if hasattr(agent, "td_rb_max_priority") and agent.td_rb_max_priority > 0:
        #     self.set_summary_statistic(
        #         "mean_td_max_priority", agent.td_rb_max_priority / agent.td_tracker_n
        #     )

        if hasattr(agent, "loss_tracker_n") and agent.loss_tracker_n > 0:
            self.set_summary_statistic(
                "mean_loss", agent.loss_tracker / agent.loss_tracker_n
            )

        if hasattr(agent, "q_value_tracker_n") and agent.q_value_tracker_n > 0:
            self.set_summary_statistic(
                "mean_q_value", agent.q_value_tracker / agent.q_value_tracker_n
            )

        if hasattr(agent, "q_value_diff_tracker") and agent.q_value_tracker_n > 0:
            self.set_summary_statistic(
                "mean_q_value_diff", agent.q_value_diff_tracker / agent.q_value_tracker_n
            )

        # -- Reward metrics --
        if hasattr(agent, "reward_tracker_n") and agent.reward_tracker_n > 0:
            self.set_summary_statistic(
                "mean_shaped_reward", agent.reward_tracker / agent.reward_tracker_n
            )

        # if self.task_feedback.num_feedbacks > 0:
        #     self.set_summary_statistic(
        #         "mean_portfolio_change",
        #         self.task_feedback.ttl_reward / self.task_feedback.num_feedbacks,
        #     )

        # -- Agent state --
        self.set_summary_statistic("exploration_rate", agent.expl_rate)
        # self.set_summary_statistic("n_updates", agent.n_updates)
        # self.set_summary_statistic("replay_buffer_size", agent.rb.size)

        # -- Action distribution (per env-step fractions) --
        if hasattr(agent, "action_total") and agent.action_total > 0:
            self.set_summary_statistic(
                "action_frac_flat", agent.action_flat_count / agent.action_total
            )
            self.set_summary_statistic(
                "action_frac_long", agent.action_long_count / agent.action_total
            )

        # -- Free-decision action distribution (only bars where FLAT was legal) --
        if hasattr(agent, "action_total_free") and agent.action_total_free > 0:
            self.set_summary_statistic(
                "free_action_frac_flat",
                agent.action_flat_count_free / agent.action_total_free,
            )
            self.set_summary_statistic(
                "free_action_frac_long",
                agent.action_long_count_free / agent.action_total_free,
            )

        # -- Per-action Q split (FLAT vs LONG means) --
        if hasattr(agent, "q_action_tracker_n") and agent.q_action_tracker_n > 0:
            self.set_summary_statistic(
                "mean_q_flat", agent.q_flat_tracker / agent.q_action_tracker_n
            )
            self.set_summary_statistic(
                "mean_q_long", agent.q_long_tracker / agent.q_action_tracker_n
            )

        # -- Reward component breakdown (per replay-sample means) --
        if hasattr(agent, "reward_component_n") and agent.reward_component_n > 0:
            n = agent.reward_component_n
            self.set_summary_statistic("mean_commission", agent.comm_tracker / n)
            self.set_summary_statistic("mean_hold_cost", agent.hold_cost_tracker / n)
            self.set_summary_statistic(
                "mean_phi_shaping", agent.phi_shaping_tracker / n
            )
            self.set_summary_statistic(
                "mean_edge_reward", agent.edge_reward_tracker / n
            )

        # -- Per-action Φ split (detects drawdown-asymmetry failure mode) --
        if hasattr(agent, "phi_long_n") and agent.phi_long_n > 0:
            self.set_summary_statistic(
                "mean_phi_long", agent.phi_long_tracker / agent.phi_long_n
            )
        if hasattr(agent, "phi_flat_n") and agent.phi_flat_n > 0:
            self.set_summary_statistic(
                "mean_phi_flat", agent.phi_flat_tracker / agent.phi_flat_n
            )

        # -- TD clip rate (detects Q-divergence saturation) --
        if hasattr(agent, "td_clip_total") and agent.td_clip_total > 0:
            self.set_summary_statistic(
                "td_clip_rate", agent.td_clip_count / agent.td_clip_total
            )

        # -- Boltzmann exploration diagnostic --
        if hasattr(agent, "boltz_sample_count") and agent.boltz_sample_count > 0:
            self.set_summary_statistic(
                "boltzmann_argmax_rate",
                agent.boltz_argmax_count / agent.boltz_sample_count,
            )

        self.log(
            "{} - TotalPortfolioValue: {}".format(
                self.time, self.portfolio.total_portfolio_value
            )
        )
        self.log("{} - CashBook: {}".format(self.time, self.portfolio.cash_book))
