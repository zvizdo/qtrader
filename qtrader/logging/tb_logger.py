"""
Dedicated TensorBoard logging module for DQN training.

Encapsulates all TensorBoard logic so the training loop and agent code
stay clean. Instantiate one ``TrainingLogger`` per training run and call
``log_train_step`` / ``log_eval_step`` after each backtest completes.
"""

from __future__ import annotations

import json
import tensorflow as tf
from typing import Any, Dict, Optional


def _safe_float(d: dict, *keys, default: float = 0.0) -> float:
    """Walk *keys* into nested dict *d*, returning *default* on any miss."""
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


class TrainingLogger:
    """Encapsulates TensorBoard scalar logging for DQN training & eval."""

    def __init__(self, log_dir: str) -> None:
        self._writer = tf.summary.create_file_writer(logdir=log_dir)

    # ------------------------------------------------------------------
    # TRAIN metrics (logged every iteration after a TRAIN backtest)
    # ------------------------------------------------------------------
    def log_train_step(self, step: int, stats: dict) -> None:
        """Log metrics from a completed TRAIN backtest.

        Expected custom statistics (set via ``set_summary_statistic`` in
        ``main.py``):
            - mean_td_error
            - mean_portfolio_change   (renamed from mean_reward)
            - mean_shaped_reward      (actual DQN training reward)
            - exploration_rate
            - n_updates
            - replay_buffer_size
            - mean_loss
            - mean_q_value
            - mean_q_value_diff
        """
        s = stats.get("statistics", {})
        perf = stats.get("totalPerformance", {})

        with self._writer.as_default(step=step):
            # -- Core DQN convergence signals --
            if "mean_td_error" in s:
                tf.summary.scalar("train/mean_td_error", float(s["mean_td_error"]))
            if "mean_td_max_priority" in s:
                tf.summary.scalar("train/mean_td_max_priority", float(s["mean_td_max_priority"]))
            if "mean_loss" in s:
                tf.summary.scalar("train/mean_loss", float(s["mean_loss"]))
            if "mean_q_value" in s:
                tf.summary.scalar("train/mean_q_value", float(s["mean_q_value"]))
            if "mean_q_value_diff" in s:
                tf.summary.scalar("train/mean_q_value_diff", float(s["mean_q_value_diff"]))

            # -- Reward signals --
            if "mean_shaped_reward" in s:
                tf.summary.scalar(
                    "train/mean_shaped_reward", float(s["mean_shaped_reward"])
                )
            if "mean_portfolio_change" in s:
                tf.summary.scalar(
                    "train/mean_portfolio_change", float(s["mean_portfolio_change"])
                )

            # -- Agent state --
            if "exploration_rate" in s:
                tf.summary.scalar(
                    "train/exploration_rate", float(s["exploration_rate"])
                )
            if "n_updates" in s:
                tf.summary.scalar("train/n_updates", float(s["n_updates"]))
            if "replay_buffer_size" in s:
                tf.summary.scalar(
                    "train/replay_buffer_size", float(s["replay_buffer_size"])
                )

            # -- Training PnL --
            pnl = (
                _safe_float(perf, "portfolioStatistics", "endEquity")
                - _safe_float(perf, "portfolioStatistics", "startEquity")
            )
            tf.summary.scalar("train/profit", pnl)
            tf.summary.scalar(
                "train/num_trades",
                _safe_float(perf, "tradeStatistics", "totalNumberOfTrades"),
            )

            # -- Action distribution --
            for key in (
                "action_frac_flat",
                "action_frac_long",
                "free_action_frac_flat",
                "free_action_frac_long",
            ):
                if key in s:
                    tf.summary.scalar(f"train/{key}", float(s[key]))

            # -- Per-action Q split --
            for key in ("mean_q_flat", "mean_q_long"):
                if key in s:
                    tf.summary.scalar(f"train/{key}", float(s[key]))

            # -- Reward component breakdown --
            for key in (
                "mean_commission",
                "mean_hold_cost",
                "mean_phi_shaping",
                "mean_edge_reward",
                "mean_phi_long",
                "mean_phi_flat",
            ):
                if key in s:
                    tf.summary.scalar(f"train/{key}", float(s[key]))

            # -- TD clip saturation (Q-divergence early warning) --
            if "td_clip_rate" in s:
                tf.summary.scalar("train/td_clip_rate", float(s["td_clip_rate"]))

            # -- Boltzmann exploration diagnostic --
            if "boltzmann_argmax_rate" in s:
                tf.summary.scalar(
                    "train/boltzmann_argmax_rate",
                    float(s["boltzmann_argmax_rate"]),
                )

        self._writer.flush()

    # ------------------------------------------------------------------
    # EVAL metrics (logged every n_test iterations)
    # ------------------------------------------------------------------
    def log_eval_step(self, step: int, stats: dict, window_name: str = "chop") -> None:
        """Log metrics from a completed EVAL backtest under ``eval_{window_name}/`` prefix."""
        perf = stats.get("totalPerformance", {})

        pnl = (
            _safe_float(perf, "portfolioStatistics", "endEquity")
            - _safe_float(perf, "portfolioStatistics", "startEquity")
        )
        prefix = f"eval_{window_name}"

        with self._writer.as_default(step=step):
            tf.summary.scalar(f"{prefix}/profit", pnl)
            tf.summary.scalar(
                f"{prefix}/sharpe_ratio",
                _safe_float(perf, "portfolioStatistics", "sharpeRatio"),
            )
            tf.summary.scalar(
                f"{prefix}/num_trades",
                _safe_float(perf, "tradeStatistics", "totalNumberOfTrades"),
            )
            tf.summary.scalar(
                f"{prefix}/drawdown",
                _safe_float(perf, "portfolioStatistics", "drawdown"),
            )
            tf.summary.scalar(
                f"{prefix}/win_rate",
                _safe_float(perf, "tradeStatistics", "winRate"),
            )

        self._writer.flush()

    # ------------------------------------------------------------------
    # Final-eval aggregate (logged once at the very end of a run)
    # ------------------------------------------------------------------
    def log_final_eval_aggregate(self, step: int, aggregated: dict) -> None:
        """Log aggregated Sharpe/profit/trade metrics across the K randomized
        final-eval windows. Called from ``qtrader_trainer`` after the final
        iteration's multi-window eval loop.
        """
        with self._writer.as_default(step=step):
            for key in (
                "sharpe_final_mean",
                "sharpe_final_median",
                "sharpe_final_p25",
                "sharpe_final_p75",
                "num_trades_final_mean",
                "profit_final_mean",
            ):
                if key in aggregated:
                    tf.summary.scalar(f"eval_final/{key}", float(aggregated[key]))
        self._writer.flush()

    # ------------------------------------------------------------------
    # Hyperparameters (logged once at the start of a run)
    # ------------------------------------------------------------------
    def log_hyperparams(self, params: dict) -> None:
        """Write hyperparameters as a TensorBoard text summary."""
        md_lines = ["| Param | Value |", "|-------|-------|"]
        for k, v in sorted(params.items()):
            md_lines.append(f"| {k} | {v} |")
        md_text = "\n".join(md_lines)

        with self._writer.as_default(step=0):
            tf.summary.text("hyperparams", md_text)
        self._writer.flush()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Flush remaining data and close the writer."""
        self._writer.flush()
        self._writer.close()
