import argparse
import json
import optuna
from qtrader_trainer import trainer_run

TRADE_FLOOR = 15

# Recency weights for intermediate eval averaging (most recent first)
_EVAL_WEIGHTS = [0.45, 0.25, 0.15, 0.1, 0.05]

# Blended objective (unchanged since Batch 6): chop-weighted squared gate
# with a <5-trade chop floor. See TRIAL_LOG.md "Running HPO configuration".
_CHOP_WEIGHT = 0.7
_BULL_WEIGHT = 0.3
_CHOP_MIN_TRADES = 5
_CHOP_ABSTENTION_PENALTY = -0.5


def _squared_gate(sharpe, num_trades):
    """Sharpe × squared gate. Squaring kills the lottery contamination from
    <5-trade windows while keeping full credit at ≥ TRADE_FLOOR trades."""
    gate = min(1.0, num_trades / TRADE_FLOOR)
    return sharpe * gate * gate


def _blended_score(chop_sharpe, chop_trades, bull_sharpe, bull_trades):
    """Batch 6 HPO objective: chop-weighted squared-gate blend with chop
    abstention floor.

    - 0.7 weight on chop because abstention in noise is the harder problem
    - 0.3 weight on bull rewards correct directional conviction
    - Squared gate crushes 1-2 trade lottery winners
    - Chop floor (<5 trades caps score at -0.5) closes the "no-trade win"
      loophole where 0-trade chop yields gate²=0 > sharpe=-1
    """
    chop_gated = _squared_gate(chop_sharpe, chop_trades)
    if chop_trades < _CHOP_MIN_TRADES:
        chop_gated = min(chop_gated, _CHOP_ABSTENTION_PENALTY)
    bull_gated = _squared_gate(bull_sharpe, bull_trades)
    return _CHOP_WEIGHT * chop_gated + _BULL_WEIGHT * bull_gated


def _extract_eval_score(stats):
    """Squared-gate Sharpe from a single LEAN eval stats dict (intermediate
    report only — NopPruner means this is diagnostic, not pruning input)."""
    port = stats.get("totalPerformance", {}).get("portfolioStatistics", {})
    trade_st = stats.get("totalPerformance", {}).get("tradeStatistics", {})
    sh = float(port.get("sharpeRatio", 0))
    nt = int(trade_st.get("totalNumberOfTrades", 0))
    return _squared_gate(sh, nt)


def _weighted_recent_score(eval_stats):
    """Weighted average of up to 5 most-recent squared-gated Sharpe scores,
    weighting most-recent highest (0.45, 0.25, 0.15, 0.1, 0.05)."""
    recent = eval_stats[-5:]
    scores = [_extract_eval_score(s) for s in recent]
    w = _EVAL_WEIGHTS[:len(scores)]
    w_sum = sum(w)
    if w_sum == 0:
        return 0.0
    # scores are oldest-first, weights are most-recent-first — reverse to pair.
    return sum(s * wi / w_sum for s, wi in zip(reversed(scores), w))


def objective(trial, iters=150):
    def _report_evals(eval_stats, step):
        # Pruner is disabled (NopPruner in nb_study_monitor.ipynb). This
        # reporter keeps intermediate scores visible in the Optuna dashboard
        # for diagnostic purposes only — never calls trial.should_prune().
        trial.report(_weighted_recent_score(eval_stats), step)

    name = f"{trial.study.study_name}-Tr{str(trial.number).zfill(4)}"

    stats = trainer_run(
        name=name,
        iters=iters,
        params={
            # ================================================================
            # LOCKED — Model architecture (width swept in Batch 8)
            # ================================================================
            "model_n_layers": 2,
            "model_fl_size": trial.suggest_categorical("model_fl_size", [256, 384]),
            "model_shape": "flat",

            # ================================================================
            # LOCKED — Learning rate & optimizer
            # ================================================================
            "model_lr": 1e-5,

            # ================================================================
            # LOCKED — Discount factor
            # ================================================================
            "rl_gamma": 0.986,

            # ================================================================
            # LOCKED — Target network
            # ================================================================
            "target_tau": 0.005,

            # ================================================================
            # LOCKED — Update frequency & warmup
            # ================================================================
            "n_step_update": 64,
            "n_steps_warmup": 5_000,

            # ================================================================
            # LOCKED — Agent class & exploration schedule
            # ================================================================
            "agent_class": "boltzmann",
            "expl_max": 3.0,
            "expl_min": 0.30,
            "boltz_uniform_floor": 0.05,
            "expl_decay": 0.995,
            "n_steps_checkpoint": 800,

            # ================================================================
            # LOCKED — Experience replay
            # ================================================================
            "exp_memory_size": 65536,
            "exp_mini_batch_size": 256,
            "exp_alpha": 0.6,
            "exp_weighting": 0.4,
            "exp_w_inc": 1e-5,

            # ================================================================
            # LOCKED — Position sizing, cooldown, reward scales
            # ================================================================
            "invest_pct": 0.25,
            "eval_invest_pct": 0.25,
            "action_cooldown_bars": 6,
            "commission_weight": 0.25,
            "drift_window_bars": 0,
            "hold_cost_scale": 0.015,
            "hold_threshold_hours": 24.0,
            "exit_bonus_scale": 0.5,

            # ================================================================
            # SWEPT (Batch 8) — Regime features, edge_gain, model width
            # ================================================================
            "regime_features": trial.suggest_categorical("regime_features", [False, True]),
            "edge_gain": trial.suggest_categorical("edge_gain", [0.25, 0.35]),
        },
        n_test=10,
        prune=_report_evals,
    )

    try:
        total_perf = stats["totalPerformance"]
        aggregated = stats.get("aggregated")
        if not aggregated:
            raise optuna.TrialPruned(
                "Stats missing 'aggregated' key — trainer must populate "
                "randomized multi-window final eval metrics."
            )
        sh_ratio = float(aggregated["sharpe_final_mean"])
        num_trades = int(aggregated["num_trades_final_mean"])
        pnl = float(aggregated["profit_final_mean"])
        chop_sharpe = float(aggregated["chop_sharpe"])
        chop_trades = int(aggregated["chop_trades"])
        bull_sharpe = float(aggregated["bull_sharpe"])
        bull_trades = int(aggregated["bull_trades"])
    except (KeyError, TypeError, ValueError) as e:
        raise optuna.TrialPruned(f"Stats malformed or missing expected keys: {e}")

    score = _blended_score(chop_sharpe, chop_trades, bull_sharpe, bull_trades)

    user_attrs = {
        "pnl": pnl,
        "sharpe": sh_ratio,
        "num_trades": num_trades,
        "sharpe_median": float(aggregated.get("sharpe_final_median", sh_ratio)),
        "sharpe_p25": float(aggregated.get("sharpe_final_p25", sh_ratio)),
        "sharpe_p75": float(aggregated.get("sharpe_final_p75", sh_ratio)),
        "chop_sharpe": chop_sharpe,
        "chop_trades": chop_trades,
        "chop_profit": float(aggregated.get("chop_profit", 0.0)),
        "bull_sharpe": bull_sharpe,
        "bull_trades": bull_trades,
        "bull_profit": float(aggregated.get("bull_profit", 0.0)),
        "stats": json.dumps(total_perf),
    }
    for k, v in user_attrs.items():
        trial.set_user_attr(k, v)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="Study name", type=str, default="study-test")
    parser.add_argument(
        "--num-trials", help="Number of trials to run", type=int, default=1
    )
    parser.add_argument("--path", help="Study path", type=str, default=None)
    parser.add_argument("--iters", help="Training iterations per trial", type=int, default=150)

    args = parser.parse_args()
    print(args)
    study_name = args.name
    num_trials = args.num_trials
    path = args.path
    iters = args.iters

    # Pruner is enforced as NopPruner at study-creation time in
    # nb_study_monitor.ipynb; _report_evals intentionally never calls
    # trial.should_prune().
    study = optuna.load_study(study_name=study_name, storage=path)
    study.optimize(lambda t: objective(t, iters=iters), n_trials=num_trials, gc_after_trial=True)
