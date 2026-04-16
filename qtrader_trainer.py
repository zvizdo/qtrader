import numpy as np

import time
import os, shutil, pathlib
import sys
import argparse
import ast
import subprocess
import json
from datetime import datetime, timedelta

from qtrader.rlflow.persistence import DiskIndexPersistenceProvider, PersistenceJSONEncoder
from qtrader.logging import TrainingLogger


# Resolve the ``lean`` CLI binary from the same Python environment that is
# running this script.  This avoids PATH-sensitivity when the conda env
# is not activated in the shell that spawns worker subprocesses.
_LEAN_BIN = os.path.join(os.path.dirname(sys.executable), "lean")


TR_INFO__STEP = "TRAINING_INFO__STEP"

# Backtest retry config
_BACKTEST_MAX_RETRIES = 5
_BACKTEST_TIMEOUT_SECONDS = 1800*2   # 60 min hard timeout per lean backtest
_REPORT_TIMEOUT_SECONDS = 120      # 2 min hard timeout per lean report

# Training & eval window schedule
_TRAIN_PERIOD_START = datetime(2016, 1, 1)
_TRAIN_PERIOD_END = datetime(2023, 1, 1)
_TRAIN_SAMPLE_DAYS = 140

_EVAL_PERIOD_START = datetime(2023, 2, 1)
_EVAL_PERIOD_END = datetime(2026, 1, 31)
_EVAL_SAMPLE_DAYS = 280

_K_FINAL_EVAL_WINDOWS = 5

# Periodic eval windows: (name, start, end)
#   chop: ~0% HODL return — abstention-biased baseline
#   bull: ~4× BTC run — rewards correct entries
_PERIODIC_EVAL_WINDOWS = [
    ("chop", datetime(2025, 1, 15), datetime(2026, 1, 14)),
    ("bull", datetime(2020, 9, 1),  datetime(2021, 4, 1)),
]


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, dict())
        for value in values:
            key, val_str = value.split("=", 1)
            try:
                # Safely evaluate strings into numbers, tuples, or booleans
                parsed_val = ast.literal_eval(val_str)
            except (ValueError, SyntaxError):
                # Fall back to keeping it as a string (e.g., for "flat")
                parsed_val = val_str
            getattr(namespace, self.dest)[key] = parsed_val


def dump_params(config_dir_f, run_params, run_name=""):
    cfg_dir = config_dir_f(run_name)
    os.makedirs(cfg_dir, exist_ok=True)
    with open(cfg_dir.joinpath("params.json"), "wb") as f:
        f.write(json.dumps(run_params, cls=PersistenceJSONEncoder).encode())


def get_run_stats(output_path: pathlib.Path):
    with open(output_path.joinpath("config")) as f:
        backtest_id = json.load(f)["id"]
    with open(output_path.joinpath(f"{backtest_id}.json")) as f:
        return backtest_id, json.load(f)


def _get_lean_container_ids():
    """Return the set of currently-running Docker container IDs that were
    spawned by lean-cli (labelled ``is_lean_cli=true``)."""
    try:
        result = subprocess.run(
            ["docker", "ps", "-q", "--filter", "label=is_lean_cli=true"],
            capture_output=True, text=True, timeout=10,
        )
        return {cid for cid in result.stdout.strip().split() if cid}
    except Exception:
        return set()


def _stop_containers(container_ids):
    """Best-effort: stop only the given Docker container IDs."""
    for cid in container_ids:
        try:
            subprocess.run(
                ["docker", "stop", "-t", "5", cid],
                capture_output=True, timeout=15,
            )
        except Exception:
            pass


def _run_lean_backtest_subprocess(proj_path, backtest_name, output_path):
    """Run ``lean backtest`` as a subprocess with a hard timeout.

    Raises RuntimeError on non-zero exit or timeout.
    """
    cmd = [
        _LEAN_BIN, "backtest",
        str(proj_path),
        "--output", str(output_path),
        "--no-update",
        "--backtest-name", backtest_name,
        "--extra-config", "storage-limit", "107374182400",
    ]
    # Snapshot running lean containers *before* launch so we can identify
    # which container belongs to this specific backtest on timeout.
    pre_containers = _get_lean_container_ids()
    try:
        subprocess.run(
            cmd, check=True, timeout=_BACKTEST_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        print(f"BACKTEST TIMEOUT [{backtest_name}]: exceeded {_BACKTEST_TIMEOUT_SECONDS}s")
        new_containers = _get_lean_container_ids() - pre_containers
        if new_containers:
            print(f"  Stopping orphaned container(s): {new_containers}")
            _stop_containers(new_containers)
        raise RuntimeError(
            f"Backtest '{backtest_name}' timed out after {_BACKTEST_TIMEOUT_SECONDS}s"
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Backtest '{backtest_name}' failed with exit code {e.returncode}"
        ) from e


def _run_lean_report_subprocess(backtest_results, report_destination):
    """Run ``lean report`` as a subprocess with a hard timeout."""
    cmd = [
        _LEAN_BIN, "report",
        "--backtest-results", str(backtest_results),
        "--report-destination", str(report_destination),
        "--overwrite",
    ]
    pre_containers = _get_lean_container_ids()
    try:
        subprocess.run(
            cmd, check=True, timeout=_REPORT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        print(f"REPORT TIMEOUT: exceeded {_REPORT_TIMEOUT_SECONDS}s")
        new_containers = _get_lean_container_ids() - pre_containers
        if new_containers:
            print(f"  Stopping orphaned container(s): {new_containers}")
            _stop_containers(new_containers)
    except subprocess.CalledProcessError as e:
        print(f"DOCKER FAIL: lean report > exit code {e.returncode}")


def run_backtest(
    proj_path,
    config_dir_f,
    iter_dir_f,
    name,
    run_name,
    run_params,
    delete_lean_folder=True,
):
    dump_params(config_dir_f, run_params, run_name=run_name)

    output_path = iter_dir_f(run_name)
    last_exc = None
    for attempt in range(_BACKTEST_MAX_RETRIES):
        if attempt > 0:
            # Jitter on retry only — staggers concurrent workers contending
            # for the shared Docker LEAN daemon.
            time.sleep(int(np.random.randint(0, 16)))
        try:
            _run_lean_backtest_subprocess(
                proj_path,
                backtest_name=f"{name}/{run_name}",
                output_path=output_path,
            )
            last_exc = None
            break
        except Exception as e:
            print(f"BACKTEST RETRY FAILED [{run_name}]: {e}")
            last_exc = e

    if last_exc is not None:
        raise RuntimeError(
            f"All backtest attempts failed for '{run_name}'"
        ) from last_exc

    backtest_id, s = get_run_stats(output_path)

    if not delete_lean_folder:  # keep the backtest folder and add report
        bt_dst = output_path.joinpath(
            f"../../../qtrader/backtests/{name}-{run_name}"
        ).resolve()
        try:
            shutil.copytree(src=output_path, dst=bt_dst)
            _run_lean_report_subprocess(
                backtest_results=bt_dst.joinpath(f"{backtest_id}.json"),
                report_destination=output_path.joinpath("readout.html"),
            )
        except Exception as e:
            print(f"DOCKER FAIL: lean report > {e}")
        finally:
            shutil.rmtree(bt_dst, ignore_errors=True)

    else:  # delete backtest folder
        shutil.rmtree(output_path)

    shutil.rmtree(config_dir_f(run_name))
    return s


def _get_stat(stats, *keys, default=0.0):
    """Walk nested dict keys from a LEAN stats blob. Returns `default` on
    any missing key or non-numeric leaf."""
    cur = stats
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def _aggregate_window_stats(window_stats):
    """Aggregate Sharpe/trades/profit across a list of LEAN eval window
    stats dicts. Returns mean/median/p25/p75 Sharpe and mean num_trades / profit."""
    sharpes = np.array([
        _get_stat(s, "totalPerformance", "portfolioStatistics", "sharpeRatio")
        for s in window_stats
    ], dtype=float)
    num_trades = np.array([
        _get_stat(s, "totalPerformance", "tradeStatistics", "totalNumberOfTrades")
        for s in window_stats
    ], dtype=float)
    profits = np.array([
        _get_stat(s, "totalPerformance", "portfolioStatistics", "endEquity")
        - _get_stat(s, "totalPerformance", "portfolioStatistics", "startEquity")
        for s in window_stats
    ], dtype=float)

    return {
        "sharpe_final_mean": float(np.mean(sharpes)),
        "sharpe_final_median": float(np.median(sharpes)),
        "sharpe_final_p25": float(np.percentile(sharpes, 25)),
        "sharpe_final_p75": float(np.percentile(sharpes, 75)),
        "num_trades_final_mean": float(np.mean(num_trades)),
        "profit_final_mean": float(np.mean(profits)),
        "n_windows": len(window_stats),
    }


def _build_eval_run_params(base_params, start, end, seed):
    """Build run_params for an EVAL backtest. Overrides invest_pct with
    eval_invest_pct when present so randomized train invest_pct does not
    leak into eval."""
    hyperparams = dict(base_params)
    if "eval_invest_pct" in hyperparams:
        hyperparams["invest_pct"] = hyperparams["eval_invest_pct"]
    return {
        "run_type": "EVAL",
        "date_start": start,
        "date_end": end,
        "seed": seed,
        "hyperparams": hyperparams,
    }


def trainer_run(name, iters, params, n_test=5, prune=None):
    proj_path = pathlib.Path(__file__).parent.resolve()
    trial_dir = proj_path.joinpath(f"../trials/{name}").resolve()
    iter_dir_f = lambda x: trial_dir.joinpath(f"{x}").resolve()
    config_dir_f = lambda x: proj_path.joinpath(f"../storage/{name}/{x}").resolve()

    if not params:
        params_file = config_dir_f("").joinpath("params.json")
        if params_file.exists():
            with open(params_file, "r") as f:
                loaded_config = json.load(f)
                params = loaded_config.get("hyperparams", loaded_config)
        else:
            print(f"Error: 'params' not passed and '{params_file}' not found.")
            sys.exit(1)

    run_params = {"hyperparams": params}

    os.makedirs(config_dir_f(""), exist_ok=True)

    pprovider = DiskIndexPersistenceProvider(root=str(config_dir_f("")))
    dump_params(config_dir_f, run_params)

    logger = TrainingLogger(
        log_dir=str(proj_path.joinpath(f"../trials/tfboard/{name}").resolve())
    )
    logger.log_hyperparams(params)

    print(f"START [{name}]: {params}")
    step = 0
    try:
        step = pprovider.load_dict(name=TR_INFO__STEP)
    except Exception:
        pprovider.persist_dict(name=TR_INFO__STEP, obj=step)
    pprovider.close()

    train_offset_max = (_TRAIN_PERIOD_END - _TRAIN_PERIOD_START).days - _TRAIN_SAMPLE_DAYS
    eval_offset_max = (_EVAL_PERIOD_END - _EVAL_PERIOD_START).days - _EVAL_SAMPLE_DAYS

    eval_stats = []
    stats = None  # guard against iters=0

    try:
        for i in range(iters):
            # region Run Iteration
            step += 1

            # Seed by step to guarantee identical random sequences (dates, invest_pct)
            # across all trials and upon resuming interrupted trials.
            np.random.seed(42 + step)

            pprovider = DiskIndexPersistenceProvider(root=str(config_dir_f("")))
            pprovider.persist_dict(name=TR_INFO__STEP, obj=step)
            pprovider.close()
            print(f"ITERATION: {i + 1}/{iters}")

            iter_name = f"Iter{str(step).zfill(6)}"
            train_start = _TRAIN_PERIOD_START + timedelta(
                days=int(np.random.randint(0, train_offset_max))
            )
            run_params["run_type"] = "TRAIN"
            run_params["seed"] = 42 + step
            run_params["date_start"] = train_start
            run_params["date_end"] = train_start + timedelta(days=_TRAIN_SAMPLE_DAYS)

            # Handle randomized invest_pct
            run_params["hyperparams"] = dict(params)
            base_invest_pct = run_params["hyperparams"].get("invest_pct", 0.05)
            if isinstance(base_invest_pct, (list, tuple)):
                run_params["hyperparams"]["invest_pct"] = round(
                    float(np.random.uniform(base_invest_pct[0], base_invest_pct[1])), 2
                )

            stats = run_backtest(
                proj_path, config_dir_f, iter_dir_f, name, iter_name, run_params, True
            )
            logger.log_train_step(step=step, stats=stats)
            # endregion

            if (i + 1) % n_test > 0 and (i + 1) != iters:
                continue

            is_last_iter = (i + 1) == iters
            eval_name = f"Eval{str(step).zfill(6)}"

            # region Run Eval
            if is_last_iter:
                # Final eval: K randomized windows, aggregate Sharpe to remove
                # single-window luck. Seeded via 42 + step + 1000*k for
                # cross-trial comparability.
                final_eval_stats = []
                for k in range(_K_FINAL_EVAL_WINDOWS):
                    np.random.seed(42 + step + 1000 * k)
                    offset = int(np.random.randint(0, eval_offset_max))
                    eval_start_k = _EVAL_PERIOD_START + timedelta(days=offset)
                    eval_end_k = eval_start_k + timedelta(days=_EVAL_SAMPLE_DAYS)

                    eval_run_params = _build_eval_run_params(
                        params, eval_start_k, eval_end_k, 42 + step + 1000 * k
                    )
                    stats_k = run_backtest(
                        proj_path, config_dir_f, iter_dir_f, name,
                        f"{eval_name}_W{k}", eval_run_params, False
                    )
                    final_eval_stats.append(stats_k)

                aggregated = _aggregate_window_stats(final_eval_stats)

                # Also run the fixed chop + bull windows at the final iter so
                # the HPO objective can compute a blended squared-gate score
                # (§12.3 of playground/batch4_phishaping_analysis.md). At the
                # final iter the periodic branch is skipped — without this
                # block the last chop/bull snapshot is from iter n_iters - n_test.
                fixed_stats = {}
                for win_name, win_start, win_end in _PERIODIC_EVAL_WINDOWS:
                    eval_run_params = _build_eval_run_params(
                        params, win_start, win_end, 42 + step
                    )
                    stats_w = run_backtest(
                        proj_path, config_dir_f, iter_dir_f, name,
                        f"{eval_name}_final_{win_name}", eval_run_params, False,
                    )
                    fixed_stats[win_name] = stats_w
                    logger.log_eval_step(step=step, stats=stats_w, window_name=win_name)

                for win_name, stats_w in fixed_stats.items():
                    port = stats_w.get("totalPerformance", {}).get("portfolioStatistics", {})
                    trade_st = stats_w.get("totalPerformance", {}).get("tradeStatistics", {})
                    aggregated[f"{win_name}_sharpe"] = float(port.get("sharpeRatio", 0))
                    aggregated[f"{win_name}_trades"] = int(trade_st.get("totalNumberOfTrades", 0))
                    aggregated[f"{win_name}_profit"] = float(
                        port.get("endEquity", 0)
                    ) - float(port.get("startEquity", 0))

                # Return the last window's stats with aggregated attached for
                # downstream Optuna objective consumption.
                stats = final_eval_stats[-1]
                stats["aggregated"] = aggregated
                logger.log_final_eval_aggregate(step=step, aggregated=aggregated)
                eval_stats.append(stats)
            else:
                # Periodic eval: run the fixed chop/bull windows each checkpoint.
                # Only chop feeds Optuna's intermediate report (bull is TB-only).
                # If the pruner is ever re-enabled, widen eval_stats to include bull.
                window_stats = {}
                for win_name, win_start, win_end in _PERIODIC_EVAL_WINDOWS:
                    eval_run_params = _build_eval_run_params(
                        params, win_start, win_end, 42 + step
                    )
                    stats_w = run_backtest(
                        proj_path, config_dir_f, iter_dir_f, name,
                        f"{eval_name}_{win_name}", eval_run_params, False,
                    )
                    window_stats[win_name] = stats_w
                    logger.log_eval_step(step=step, stats=stats_w, window_name=win_name)

                # chop is the canonical intermediate score.
                stats = window_stats["chop"]
                eval_stats.append(stats)
            # endregion

            if not is_last_iter and prune is not None:
                prune(eval_stats, step)
    finally:
        logger.close()

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="Name", type=str, default="Study-DQN-Tr001")
    parser.add_argument("--iters", help="Iterations", type=int, default=25)
    parser.add_argument("-p", "--params", nargs="*", action=ParseKwargs)

    args, args_unkwn = parser.parse_known_args()
    print(args)
    name = args.name
    iters = args.iters
    params = args.params if args.params is not None else {}

    trainer_run(name, iters, params, n_test=10)
