"""Run E9 independently of B0. Keep development, held-out QA and Lite separate."""
import argparse
from collections import Counter
import hashlib
import json
import os
import subprocess

from .dev_run import dev_cases, record, run_split, run_version
from .full_qa import RESULTS, MODEL, cases
from .prepare import ROOT, read_rows
from .run_benchmark import install_transport_guard

FOLDER = RESULTS / "E9"


def revision():
    # Identical paths and sort order on Windows and WSL.
    source = ROOT.parent / "src/agent_system"
    files = [*source.rglob("*.py"), *ROOT.glob("*.py"), ROOT / "start_lite.sh"]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(ROOT.parent).as_posix()):
        digest.update(path.relative_to(ROOT.parent).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def validate_dev(rows, outputs, code):
    if len(outputs) != 400 or [r["id"] for r in outputs] != [r["id"] for r in dev_cases(rows)]:
        raise ValueError("Incomplete or reordered development run")
    if any(r["revision"] != code or r["model"] != MODEL or r["version"] != "E9" for r in outputs):
        raise ValueError("E9 configuration mismatch")
    if any(not any(r["status"] == "completed" and r["task"] == task for r in outputs)
           for task in ("qa", "mcq")):
        raise ValueError("No completed development examples for a task")


def require_lock():
    code = revision()
    if (FOLDER / "locked.txt").read_text().strip() != code:
        raise ValueError("E9 source changed after development")
    validate_dev(cases(), read_rows(FOLDER / "dev.jsonl"), code)


def execute(include_lite):
    install_transport_guard()
    code = revision()
    rows = cases()
    if not run_version("E9", dev_cases(rows), code):
        return
    validate_dev(rows, read_rows(FOLDER / "dev.jsonl"), code)
    if revision() != code:
        raise ValueError("E9 source changed during development")
    lock = FOLDER / "locked.txt"
    if not lock.exists():
        with lock.open("x", encoding="ascii") as out:
            out.write(code)
    require_lock()
    test = [r for r in rows if r["split"] == "test"]
    if Counter(r["task"] for r in test) != {"mcq": 320, "qa": 480}:
        raise ValueError("Unexpected test set")
    if not run_split("E9", test, code, "test"):
        return
    if include_lite and not (RESULTS / "pause").exists():
        require_lock()
        subprocess.run(["wsl.exe", "-d", "Ubuntu", "--exec", "env", "RAG_VERSION=E9",
                        "bash", "benchmarks/start_lite.sh"], cwd=ROOT.parent, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--include-lite", action="store_true")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "job.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            execute(args.include_lite)
        except Exception as exc:
            target = FOLDER / "test" if (FOLDER / "locked.txt").exists() else FOLDER
            target.mkdir(exist_ok=True)
            path = target / "progress.json"
            last = json.loads(path.read_text()) if path.exists() else {}
            if last.get("state") != "finished":
                record(target, "stopped", error=type(exc).__name__, done=last.get("done", 0),
                       current=last.get("current"))
            raise


if __name__ == "__main__":
    main()
