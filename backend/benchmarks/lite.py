"""Run the real B0 repair graph on one clean, pinned workspace at a time in WSL."""
import argparse
from datetime import datetime, timezone
from contextlib import contextmanager
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from unittest.mock import patch
from uuid import uuid4

from .download import ROOT
from .full_qa import MODEL, RESULTS, append, verify_model
from .prepare import OUT, read_rows
from .run_benchmark import install_transport_guard

E9 = os.getenv("RAG_VERSION") == "E9"
WORK = RESULTS / "E9/lite" if E9 else RESULTS / "lite"
DOCKER_ENV = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(Path.home())}


def docker(*args, timeout=120, check=True):
    return subprocess.run(["docker", *args], env=DOCKER_ENV, check=check,
                          capture_output=True, timeout=timeout)


def image_for(row):
    uid = row["id"]
    if not re.fullmatch(r"[\w.-]+__[\w.-]+-\d+", uid) or not re.fullmatch("[a-f0-9]{40}", row["base_commit"]):
        raise ValueError("Invalid instance")
    return "swebench/sweb.eval.x86_64." + uid.lower().replace("__", "_1776_") + ":latest"


@contextmanager
def image_for_case(row):
    image = image_for(row)
    exists = docker("image", "inspect", image, check=False).returncode == 0
    if not exists:
        if min(shutil.disk_usage(p).free for p in ("/mnt/c", "/mnt/d", "/")) < 20 * 1024**3:
            raise RuntimeError("Insufficient space for the next image")
        docker("pull", "--platform", "linux/amd64", image, timeout=1200)
    digest = docker("image", "inspect", image, "--format", "{{.Id}}").stdout.strip()
    try:
        yield image
    finally:
        # Release only the temporary tag this run added. Never prune shared caches.
        if not exists and docker("image", "inspect", image, "--format", "{{.Id}}").stdout.strip() == digest:
            docker("image", "rm", image, check=False)


ISOLATION = ("--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
             "--pids-limit", "384", "--memory", "6g", "--cpus", "4")


def checkout(image, commit, root):
    # Export only committed sources. No remote history, solutions or grading files.
    import io
    data = docker("run", "--rm", *ISOLATION, "-w", "/testbed", "--entrypoint", "git",
                  image, "archive", "--format=tar", commit).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root, filter="data")


def isolated_tests(image, root):
    def run(argv, cwd, timeout, env, *, offline=True):
        if not offline or cwd.resolve() != root.resolve() or argv[1:3] != ["-m", "pytest"]:
            raise ValueError("Unexpected test command")
        guard = Path(env["COVERAGE_FILE"]).parent
        if guard.parent != Path(tempfile.gettempdir()) or not guard.name.startswith("run-tests-"):
            raise ValueError("Unexpected pytest scratch directory")
        name = "b0-tests-" + uuid4().hex
        with tempfile.TemporaryDirectory(prefix="b0-test-copy-") as copy:
            shutil.copytree(root, copy, dirs_exist_ok=True, symlinks=True)
            args = [a.replace(str(root), "/testbed") for a in argv[1:]]
            command = ["run", "--rm", "--name", name, *ISOLATION, "-w", "/testbed",
                       "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                       "--mount", f"type=bind,src={copy},dst=/testbed",
                       "--mount", f"type=bind,src={guard},dst={guard}",
                       "-e", f"PYTHONPATH={guard}:/testbed:/testbed/src",
                       "-e", "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
                       "--entrypoint", "/opt/miniconda3/envs/testbed/bin/python", image, *args]
            try:
                proc = docker(*command, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                docker("rm", "-f", name, check=False)
                return None, "", "", True
            if proc.returncode in (125, 126, 127):
                raise RuntimeError(f"Docker execution failed ({proc.returncode})")
            return proc.returncode, proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace"), False
    return run


def repair(row, image):
    from agent_system.core.contracts import IssueRequest
    from agent_system.core.llm.client import create_llm_client
    from agent_system.subagents.bugfix_agent.agent import BugFixAgent
    from agent_system.subagents.bugfix_agent.backend import T03RepairBackend
    from agent_system.subagents.bugfix_agent.contracts import BugFixRequest

    with tempfile.TemporaryDirectory(prefix="b0-repair-") as temp:
        root = Path(temp)
        checkout(image, row["base_commit"], root)
        issue = IssueRequest(title=row["question"].strip().splitlines()[0][:120],
                             description=row["question"], repo_path=temp)
        try:
            backend = T03RepairBackend(root, uuid4().hex[:12], isolated_archive=True) if E9 else T03RepairBackend(root, uuid4().hex[:12])
        except (ValueError, TimeoutError) as exc:
            return dict(status="blocked", stop_reason=str(exc)[:120], model_patch="", calls=0)
        tools = import_module("agent_system.subagents.issue_agent.tools.run_tests")
        with patch.object(tools, "run_sandboxed", isolated_tests(image, root)):
            report = BugFixAgent(create_llm_client(), backend).run(BugFixRequest(issue=issue))
        return dict(status=report.status, stop_reason=report.stop_reason, model_patch=report.diff,
                    detail=report.next_steps[0][:400] if report.next_steps else "",
                    calls=report.llm_calls, tool_calls=report.tool_calls, usage_complete=report.usage_complete,
                    prompt_tokens=report.prompt_tokens, completion_tokens=report.completion_tokens)


def grade(uid):
    # The grader alone receives the original test patch and expected outcomes.
    import docker as sdk
    import pyarrow.parquet as pq
    from swebench.harness.run_evaluation import run_instance
    from swebench.harness.test_spec.test_spec import make_test_spec

    instance = next(x for x in pq.read_table(ROOT / "datasets/raw/test.parquet").to_pylist()
                    if x["instance_id"] == uid)
    pred = json.loads((WORK / f"{uid}.json").read_text())
    spec = make_test_spec(instance, namespace="swebench")
    client = sdk.from_env(timeout=1800)
    original = client.api.create_container

    def restricted(*args, **kwargs):
        kwargs["network_disabled"] = True
        return original(*args, **kwargs)

    client.api.create_container = restricted
    result = run_instance(spec, pred, False, False, client, "gemma-e9" if E9 else "gemma-b0", timeout=900)
    if not result or not result.get("completed"):
        raise RuntimeError(f"Harness did not finish {uid}")
    (WORK / f"{uid}.grade.json").write_text(json.dumps(result))


def evaluate(row):
    uid = row["id"]
    with image_for_case(row) as image:
        path = WORK / f"{uid}.json"
        if not path.exists():
            start = time.monotonic()
            prediction = repair(row, image)
            if prediction["stop_reason"].startswith("provider_"):
                raise RuntimeError(prediction["stop_reason"])
            prediction.update(instance_id=uid, model_name_or_path=MODEL, seconds=round(time.monotonic()-start, 3))
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(prediction))
            temp.replace(path)
        pred = json.loads(path.read_text())
        resolved = False
        if pred["model_patch"].strip():
            harness = Path.home() / ".cache/coding-agent-b0/harness4/bin/python"
            subprocess.run([str(harness), "-m", "benchmarks.lite", "--grade", uid], cwd=WORK,
                           env={**DOCKER_ENV, "RAG_VERSION": "E9" if E9 else "", "PYTHONPATH": f"{ROOT.parent}:{ROOT.parent}/src"},
                           check=True, timeout=1500)
            resolved = json.loads((WORK / f"{uid}.grade.json").read_text())["resolved"]
        return dict(id=uid, resolved=resolved, has_patch=bool(pred["model_patch"].strip()),
                    **{k: v for k, v in pred.items() if k not in ("model_patch", "instance_id")})


def progress(state, current=None):
    path = WORK / "outcomes.jsonl"
    rows = read_rows(path) if path.exists() else []
    summary = dict(state=state, current=current, updated=datetime.now(timezone.utc).isoformat(),
                   model=MODEL, done=len(rows), total=300, resolved=sum(r["resolved"] for r in rows),
                   with_patch=sum(r["has_patch"] for r in rows), calls=sum(r["calls"] for r in rows),
                   usage_complete=sum(bool(r.get("usage_complete")) for r in rows),
                   tokens=sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows if r.get("usage_complete")))
    tmp = WORK / "progress.tmp"
    tmp.write_text(json.dumps(summary, indent=2))
    tmp.replace(WORK / "progress.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grade")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    if args.grade:
        grade(args.grade)
        return
    if not args.live:
        parser.error("Explicit --live required")
    if E9:
        from .e9_run import require_lock
        require_lock()
    import fcntl
    WORK.mkdir(exist_ok=True, parents=True)
    lock = (WORK / "job.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    install_transport_guard()
    verify_model()
    rows = [r for r in read_rows(OUT / "test.jsonl") if r["task"] == "repair"]
    rows.sort(key=lambda r: (r["repo"] != "psf/requests", r["repo"] != "pallets/flask", r["repo"]))
    path = WORK / "outcomes.jsonl"
    done = {r["id"] for r in read_rows(path)} if path.exists() else set()
    failures = 0
    for row in [r for r in rows if r["id"] not in done][:args.limit]:
        if (RESULTS / "pause").exists():
            progress("paused")
            return
        progress("running", row["id"])
        print("Starting", row["id"], flush=True)
        try:
            result = evaluate(row)
        except (subprocess.SubprocessError, RuntimeError, OSError) as exc:
            failures += 1
            append(WORK / "infrastructure.jsonl", dict(id=row["id"], error=type(exc).__name__,
                   detail=str(exc)[:300], updated=datetime.now(timezone.utc).isoformat()))
            if failures >= 3 or str(exc).startswith(("provider_", "Insufficient space")):
                progress("stopped", row["id"])
                raise
            continue
        failures = 0
        append(path, result)
        print(row["id"], result["status"], result["stop_reason"], result["resolved"], flush=True)
    progress("finished" if len(read_rows(path)) == len(rows) else "incomplete")


if __name__ == "__main__":
    main()
