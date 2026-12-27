"""Resume the B0 QA/MCQ pass. Reviewer labels never enter the inference process."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import time
import urllib.request

from .prepare import OUT, ROOT, read_rows
from .run_benchmark import install_transport_guard, run_row

B0 = "40b9896e273b8ce1a7e5cf35ec10c97b3aaee141"
MODEL = "gemma-4-26b"
RESULTS = ROOT / "results"
PROGRESS = RESULTS / "b0-progress.json"


def cases():
    path = OUT / "benchmark_1500.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "08c677a9260f15fa8bd696aa0211081f7c71a9f12b3b2189bd0042db4d36aa8b":
        raise ValueError("Dataset differs from B0")
    rows = [r for r in read_rows(path) if r["task"] in ("mcq", "qa")]
    order = ["requests", "flask", "marshmallow", "seaborn", "pytest", "pylint"]
    return sorted(rows, key=lambda r: (r["split"] != "dev",
                                      order.index(r["repo"]) if r["repo"] in order else len(order),
                                      r["repo"], r["task"], r["id"]))


def result_path(row):
    return RESULTS / f"{row['split']}-{row['task']}-{row['repo']}.jsonl"


def previous(rows):
    expected = {r["id"]: r for r in rows}
    done = {}
    pilot_ids = {r["id"] for r in read_rows(OUT / "pilot.jsonl")}
    pilot = RESULTS / "pilot.jsonl"
    for path in [pilot, *sorted({result_path(r) for r in rows})]:
        if not path.exists():
            continue
        for item in read_rows(path):
            uid = item["id"]
            if uid not in expected or uid in done:
                raise ValueError(f"Unexpected or repeated ID: {uid}")
            if path == pilot and uid not in pilot_ids or path != pilot and result_path(expected[uid]) != path:
                raise ValueError(f"Wrong output for {uid}")
            if "error" in item:
                raise ValueError(f"Unresolved error in {path.name}")
            done[uid] = item
    return done


def verify_model():
    url = os.environ["LLM_BASE_URL"].rstrip("/")
    if (url != "https://llm.uit.edu.vn/gemma/v1" or os.getenv("LLM_PROVIDER") != "openai_compatible"
            or os.getenv("LLM_MODEL") != MODEL or os.getenv("RAG_STRATEGY") != "adaptive"
            or os.getenv("AGENT_MODEL_HTTP") != "allow"):
        raise ValueError("Expected Gemma UIT, adaptive, HTTP approved")
    request = urllib.request.Request(url + "/models")
    request.add_unredirected_header("Authorization", "Bearer " + os.environ["LLM_API_KEY"])
    with urllib.request.urlopen(request, timeout=15) as response:
        if MODEL not in {m["id"] for m in json.load(response)["data"]}:
            raise ValueError("Required Gemma model unavailable")


def snapshot(rows, done, state, current=None):
    counts = Counter(f"{r['split']}_{r['task']}" for r in rows if r["id"] in done)
    used = [v for v in done.values() if v.get("usage_complete")]
    report = dict(baseline=B0, model=MODEL, pid=os.getpid(), state=state, current=current,
                  updated=datetime.now(timezone.utc).isoformat(), qa_and_mcq_done=len(done),
                  qa_and_mcq_total=len(rows), by_group=counts, usage_complete=len(used),
                  tokens=sum(v["prompt_tokens"] + v["completion_tokens"] for v in used),
                  status=Counter(v.get("status") for v in done.values()))
    temp = PROGRESS.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2), encoding="utf8")
    temp.replace(PROGRESS)


def append(path, value):
    with path.open("a", encoding="utf8") as out:
        print(json.dumps(value, ensure_ascii=False), file=out, flush=True)
        os.fsync(out.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Expected a positive limit")
    RESULTS.mkdir(exist_ok=True)
    lock = (RESULTS / "b0.lock").open("a+b")
    if os.name == "nt":
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = cases()
    done = previous(rows)
    install_transport_guard()
    os.environ["TRACE_DIR"] = str(RESULTS / "traces")
    from agent_system.subagents.rag_agent import query_codebase

    uid = None
    try:
        subprocess.run(["git", "diff", "--exit-code", "--quiet", B0, "--", "src"],
                       cwd=ROOT.parent, check=True)
        verify_model()
        attempts = 0
        for row in rows:
            uid = row["id"]
            if uid in done:
                continue
            if attempts >= args.limit or (RESULTS / "pause").exists():
                snapshot(rows, done, "paused", uid)
                return
            snapshot(rows, done, "running", uid)
            for retry in range(3):
                result = run_row(row, query_codebase)
                if "error" not in result:
                    break
                append(RESULTS / "b0.errors.jsonl", dict(id=uid, retry=retry, **result))
                if retry == 2 or result["error"] not in ("connection_error", "timeout", "api_error"):
                    raise RuntimeError(f"Incomplete {uid}: {result['error']}")
                time.sleep(30 * (retry + 1))
                verify_model()
            done[uid] = dict(id=uid, **result)
            append(result_path(row), done[uid])
            attempts += 1
            print(len(done), uid, result["status"], result["seconds"], flush=True)
        snapshot(rows, done, "finished")
    except BaseException:
        snapshot(rows, done, "stopped", uid)
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
