"""Read-only Gemma pilot. No reference answers or oracle snippets in model input."""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

from .download import ROOT
from .prepare import OUT, read_rows


def install_transport_guard():
    """Only affect this command's process. Never resend credentials after a redirect."""
    from agent_system.core.llm.model_http import _NoRedirect

    urllib.request.install_opener(urllib.request.build_opener(_NoRedirect()))


def prompt(row):
    if row["task"] == "qa":
        return row["question"]
    if row["task"] != "mcq":
        raise ValueError("Use the official SWE-bench harness for repair")
    options = "\n".join(f"{letter}) {row['options'][letter]}" for letter in "ABCD")
    return (f"{row['question']}\n{options}\nChoose one option. Begin with 'Choice: X' "
            "where X is A, B, C or D. Cite supporting source code.")


def choice(text):
    clean = text.replace("*", "").replace("\x60", "").strip()
    marked = re.findall(r"^\s*(?:choice|answer|đáp án|option)\s*[:\-]?\s*([A-D])\b", clean, re.I | re.M)
    if marked:
        unique = {s.upper() for s in marked}
        return unique.pop() if len(unique) == 1 else None
    match = re.match(r"^([A-D])(?:$|[.):]|\s*\n)", clean)
    return match[1] if match else None


def repository(row):
    if row["task"] == "mcq":
        root = ROOT / "repos" / row["repo"]
    else:
        root = ROOT / "repos/qa" / row["repo"]
    if not root.is_dir() or not root.resolve().is_relative_to((ROOT / "repos").resolve()):
        raise ValueError("Missing verified repository")
    if row["task"] == "qa":
        def git(*args):
            return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
        if (not git("rev-parse", "HEAD").startswith(row["base_commit"])
                or git("status", "--porcelain", "--ignored")):
            raise ValueError(f"Expected a clean {row['repo']} at {row['base_commit']}")
    return root


def run_row(row, query):
    root = repository(row)
    start = time.monotonic()
    try:
        result = query(prompt(row), str(root))
        trace = result["trace"]
        last = trace[-1]
        usage = last.get("tokens") or {}
        failure = next((e for e in trace if e["step"] == "llm_call_failed"), None)
        if failure and last.get("status") != "completed":
            return dict(error=failure.get("error_type", "provider_error"),
                        seconds=round(time.monotonic() - start, 3),
                        calls=sum(e["step"] == "llm_call" for e in trace),
                        usage_complete=False)
        return dict(answer=result["answer"], grounded=result["grounded"],
                    status=last.get("status", "unknown"),
                    seconds=round(time.monotonic() - start, 3),
                    calls=sum(e["step"] == "llm_call" for e in trace),
                    prompt_tokens=usage.get("prompt"), completion_tokens=usage.get("completion"),
                    usage_complete=last.get("usage_complete", False),
                    fusion=next((e.get("fusion") for e in trace if e["step"] == "rag_retrieval"), None))
    except Exception as exc:
        return dict(error=type(exc).__name__, seconds=round(time.monotonic() - start, 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--split", choices=["pilot", "dev", "test"], default="pilot")
    parser.add_argument("--task", choices=["mcq", "qa"], default="mcq")
    parser.add_argument("--repo")
    args = parser.parse_args()
    if (os.getenv("LLM_PROVIDER") != "openai_compatible" or os.getenv("LLM_MODEL") != "gemma-4-26b"
            or os.getenv("RAG_STRATEGY") != "adaptive" or os.getenv("AGENT_MODEL_HTTP") != "allow"):
        parser.error("Expected approved Gemma adaptive configuration")
    install_transport_guard()
    results = ROOT / "results"
    if os.getenv("RAG_VERSION"):
        parser.error("Use benchmarks.dev_run for versioned development runs")
    if os.getenv("RAG_P0") == "1":
        if args.split != "pilot" or args.task != "mcq":
            parser.error("P0 screening is limited to the development pilot")
        results = results / ("p0_p1" if os.getenv("RAG_P1") == "1" else "p0")
    results.mkdir(parents=True, exist_ok=True)
    os.environ["TRACE_DIR"] = str(results / "traces")
    from agent_system.subagents.rag_agent import query_codebase

    rows = [row for row in read_rows(OUT / f"{args.split}.jsonl")
            if row["task"] == args.task and (not args.repo or row["repo"] == args.repo)]
    if not rows or args.limit < 1 or (args.split != "pilot" and not args.repo):
        parser.error("Select one matching repository outside pilot and a positive limit")
    if args.split == "pilot" and args.repo:
        parser.error("Pilot uses a fixed pair of repositories")
    name = "pilot" if args.split == "pilot" else f"{args.split}-{args.task}-{args.repo}"
    path = results / f"{name}.jsonl"
    done = {item["id"] for item in read_rows(path)} if path.exists() else set()
    with path.open("a", encoding="utf8") as out:
        for row in rows[:args.limit]:
            if row["id"] in done:
                continue
            result = run_row(row, query_codebase)
            print(row["id"], result.get("status", result.get("error")), result.get("calls"),
                  result["seconds"], result.get("prompt_tokens"), flush=True)
            if "error" in result:
                with path.with_suffix(".errors.jsonl").open("a", encoding="utf8") as errors:
                    print(json.dumps(dict(id=row["id"], **result)), file=errors)
                raise SystemExit("Incomplete request. Correct the failure before resuming this ID.")
            print(json.dumps(dict(id=row["id"], **result)), file=out, flush=True)


if __name__ == "__main__":
    main()
