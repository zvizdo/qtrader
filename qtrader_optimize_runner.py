import argparse
import os
import subprocess
import uuid
import time

_SPAWN_STAGGER_SECONDS = 3
_POLL_INTERVAL_SECONDS = 5
_TERMINATE_GRACE_SECONDS = 5

# If a worker's log file has not been modified for this many seconds, the
# worker is considered stuck (typically a Docker/LEAN hang) and is killed.
_HEARTBEAT_TIMEOUT_SECONDS = 1800  # 30 minutes


def _get_lean_container_ids():
    """Return the set of currently-running lean-cli Docker container IDs."""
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


def _kill_worker(uid, proc, pre_containers):
    """Terminate a worker process and stop only the Docker containers it
    spawned (containers present now but absent from *pre_containers*)."""
    proc.terminate()
    try:
        proc.wait(timeout=_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
    orphans = _get_lean_container_ids() - pre_containers
    if orphans:
        print(f"RUNNER: Stopping orphaned container(s) for UID {uid}: {orphans}")
        _stop_containers(orphans)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", help="Trials to run in parallel", type=int, default=2)

    parser.add_argument("--name", help="Study name", type=str, default='study-test')
    parser.add_argument("--num-trials", help="Number of trials to run", type=int, default=10)
    parser.add_argument("--path", help="Study path", type=str, default='trial.db')
    parser.add_argument("--iters", help="Training iterations per trial", type=int, default=150)

    args = parser.parse_args()
    print(args)
    n_jobs = args.n_jobs
    study_name = args.name
    num_trials = args.num_trials
    path = args.path
    iters = args.iters

    os.makedirs('./backtests/logs', exist_ok=True)

    trials_ran = 0
    # Each worker: (uid, proc, log_path, last_heartbeat, pre_containers)
    # pre_containers is the set of lean-cli container IDs that existed
    # *before* this worker was spawned, so we never stop sibling containers.
    workers = []

    try:
        while trials_ran < num_trials or workers:
            now = time.monotonic()

            # Iterate a snapshot and rebuild workers in-place to keep only
            # still-running processes.
            still_running = []
            for uid, proc, log_path, last_hb, pre_cont in workers:
                rc = proc.poll()
                if rc is not None:
                    print(f"RUNNER: Trial finished! Return code: {rc}; UID: {uid}")
                else:
                    # Update heartbeat if the log file was recently written to.
                    try:
                        mtime = os.path.getmtime(log_path)
                        if mtime > last_hb:
                            last_hb = now  # reset countdown
                    except OSError:
                        pass  # file may not exist yet right after spawn

                    silent_seconds = now - last_hb
                    if silent_seconds >= _HEARTBEAT_TIMEOUT_SECONDS:
                        print(
                            f"RUNNER: Trial UID {uid} has produced no output "
                            f"for {int(silent_seconds)}s — killing as stuck."
                        )
                        _kill_worker(uid, proc, pre_cont)
                    else:
                        still_running.append((uid, proc, log_path, last_hb, pre_cont))
            workers = still_running

            for _ in range(len(workers), n_jobs):
                if trials_ran >= num_trials:
                    break
                uid = uuid.uuid4().hex
                log_path = f'./backtests/logs/{uid}.txt'
                log_file = open(log_path, 'w+')
                # Snapshot *before* spawning so we know which containers
                # belong to sibling trials and must not be touched.
                pre_containers = _get_lean_container_ids()
                try:
                    proc = subprocess.Popen(
                        ["python", "qtrader_optimize.py",
                         "--name", study_name,
                         "--path", path,
                         "--num-trials", "1",
                         "--iters", str(iters)],
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        universal_newlines=True,
                    )
                except Exception:
                    log_file.close()
                    raise
                workers.append((uid, proc, log_path, time.monotonic(), pre_containers))
                trials_ran += 1
                print(f"RUNNER: New trial ran; Total: {trials_ran}")
                # Stagger spawns so each worker can atomically claim a WAITING
                # enqueued trial before the next worker calls study.ask().
                # Without this, fast parallel launches race on the SQLite study
                # and multiple workers pick up the same enqueued params.
                time.sleep(_SPAWN_STAGGER_SECONDS)

            time.sleep(_POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nRUNNER: Interrupted by user. Terminating trials...")
    finally:
        for uid, proc, log_path, last_hb, pre_cont in workers:
            if proc.poll() is None:
                print(f"RUNNER: Terminating trial UID {uid}...")
                _kill_worker(uid, proc, pre_cont)
