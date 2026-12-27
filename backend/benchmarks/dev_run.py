"""Run V1 and V2 concurrently on the same development split."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from .full_qa import RESULTS, MODEL, append, cases
from .parallel_b0 import check_provider as verify_model
from .run_benchmark import install_transport_guard, run_row


def dev_cases(rows):
    selected = [r for r in rows if r["split"] == "dev"]
    if (Counter(r["task"] for r in selected) != {"qa": 240, "mcq": 160}
            or len({r["id"] for r in selected}) != 400):
        raise ValueError("Expected 400 unique development cases")
    return selected


def fingerprint():
    backend = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in ("src/agent_system", "benchmarks"):
        root = backend / name
        paths = root.rglob("*.py") if name.startswith("src") else root.glob("*.py")
        for path in sorted(paths):
            digest.update(path.relative_to(backend).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def record(folder, state, **details):
    path = folder / "progress.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(state=state, pid=os.getpid(), updated=datetime.now(timezone.utc).isoformat(),
                                    **details), indent=2), encoding="utf8")
    temp.replace(path)


def run_version(version, rows, revision):
    if version == "E9":
        dev_cases(rows)
    elif version not in {"V1", "V2"}:
        raise ValueError("Unknown development version")
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("Only development cases are supported")
    return run_split(version, rows, revision, "dev")


def run_split(version, rows, revision, split):
    if any(r["split"] != split for r in rows) or (split != "dev" and (split != "test" or version != "E9")):
        raise ValueError("Unexpected split")
    from agent_system.subagents.rag_agent import query_codebase
    from agent_system.subagents.rag_agent.service import clear_rag_cache
    from .prepare import read_rows

    clear_rag_cache()

    folder = RESULTS / version
    if split == "test":
        folder = folder / "test"
    folder.mkdir(exist_ok=True, parents=True)
    os.environ.update(RAG_VERSION=version, RAG_P0="0", RAG_P1="0", RAG_LIVE_DENSE="0",
                      TRACE_DIR=str(folder / "traces"))
    path = folder / f"{split}.jsonl"
    items = read_rows(path) if path.exists() else []
    if any(r["revision"] != revision or r["version"] != version for r in items) or (
            [r["id"] for r in items] != [r["id"] for r in rows[:len(items)]]):
        raise ValueError("Results belong to a different configuration or case order")
    if len(items) < len(rows):
        verify_model()
    for i, row in enumerate(rows[len(items):], len(items)):
        if (RESULTS / "pause").exists():
            record(folder, "paused", done=i, total=len(rows))
            return False
        record(folder, "running", done=i, total=len(rows), current=row["id"], revision=revision)
        for retry in range(3):
            result = run_row(row, query_codebase)
            if "error" not in result:
                break
            append(folder / "errors.jsonl", dict(id=row["id"], retry=retry, **result))
            if retry == 2 or result["error"] not in {"timeout", "connection_error", "api_error"}:
                record(folder, "stopped", current=row["id"], done=i, error=result["error"])
                raise RuntimeError(f"Incomplete {row['id']}")
            time.sleep(30 * (retry + 1))
            verify_model()
        append(path, dict(id=row["id"], task=row["task"], repo=row["repo"], version=version,
                          model=MODEL, revision=revision, retry=retry, **result))
        print(version, i + 1, row["id"], result["status"], flush=True)
    record(folder, "finished", done=len(rows), total=len(rows), revision=revision)
    return True


def run_isolated(version, rows, revision):
    if fingerprint() != revision:
        raise ValueError("Source changed before worker startup")
    install_transport_guard()
    return run_version(version, rows, revision)


def run_parallel(folder, rows, revision):
    versions = ("V1", "V2")
    record(folder, "running", versions=versions, cases_each=len(rows), revision=revision)
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_isolated, v, rows, revision) for v in versions]
        results = [job.result() for job in jobs]
    record(folder, "finished" if all(results) else "paused", versions=versions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    rows = dev_cases(cases())
    folder = RESULTS / "dev_queue"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "job.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_parallel(folder, rows, fingerprint())
        except Exception as exc:
            record(folder, "stopped", error=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
