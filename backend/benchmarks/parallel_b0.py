"""Resume a clean B0 checkout with two isolated readers and one checkpoint writer."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
import subprocess
import time
from urllib.error import HTTPError, URLError

from . import full_qa as qa
from .run_benchmark import install_transport_guard, run_row


def predict(row):
    install_transport_guard()
    os.environ["TRACE_DIR"] = str(qa.RESULTS / "traces" / str(os.getpid()))
    from agent_system.subagents.rag_agent import query_codebase

    return run_row(row, query_codebase)


def check_provider():
    for attempt in range(6):
        try:
            qa.verify_model()
            return
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 502, 503, 504):
                raise
            if attempt == 5:
                raise
            delay = 60 * 2 ** attempt
            if isinstance(exc, HTTPError):
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            print("Provider unavailable, waiting", delay, flush=True)
            time.sleep(delay)


def schedule(rows, done, pool, workers=2):
    pending = deque(r for r in rows if r["id"] not in done)
    active = {}
    retries = Counter()
    capacity = workers
    recovery = 0
    cooldown = 0
    fatal = None
    while pending or active:
        paused = (qa.RESULTS / "pause").exists()
        if not paused and not fatal and not active and cooldown:
            qa.snapshot(rows, done, "cooldown", pending[0]["id"])
            time.sleep(cooldown)
            check_provider()
            cooldown = 0
            continue
        while pending and len(active) < capacity and not (paused or fatal or cooldown):
            row = pending.popleft()
            active[pool.submit(predict, row)] = (row, capacity)
        if not active:
            if fatal:
                raise fatal
            qa.snapshot(rows, done, "paused")
            return
        ids = [row["id"] for row, _ in active.values()]
        qa.snapshot(rows, done, "running", ids[0])
        print("Active", *ids, flush=True)
        finished, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in finished:
            row, limit = active.pop(future)
            uid = row["id"]
            try:
                result = future.result()
            except Exception as exc:
                fatal = exc
                continue
            if "error" in result:
                qa.append(qa.RESULTS / "b0.errors.jsonl", dict(id=uid, retry=retries[uid], **result))
                retries[uid] += 1
                if retries[uid] > 5 or result["error"] not in ("connection_error", "timeout", "api_error"):
                    fatal = RuntimeError(f"Incomplete {uid}: {result['error']}")
                    continue
                pending.appendleft(row)
                capacity, recovery = 1, 0
                cooldown = max(cooldown, 60 * 2 ** (retries[uid] - 1))
                continue
            item = dict(id=uid, worker_limit=limit, retry=retries[uid], **result)
            qa.append(qa.result_path(row), item)
            done[uid] = item
            print(len(done), uid, result["status"], result["seconds"], flush=True)
            if capacity == 1 and not cooldown:
                recovery += 1
                if recovery >= 5:
                    capacity = workers
    if fatal:
        raise fatal
    qa.snapshot(rows, done, "finished")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", required=True, action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with (qa.RESULTS / "b0.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = qa.cases()
        done = qa.previous(rows)
        try:
            subprocess.run(["git", "diff", "--exit-code", "--quiet", qa.B0, "--", "src"],
                           cwd=qa.ROOT.parent, check=True)
            install_transport_guard()
            check_provider()
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                schedule(rows, done, pool, args.workers)
        except BaseException:
            qa.snapshot(rows, done, "stopped")
            raise


if __name__ == "__main__":
    main()
