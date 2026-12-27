"""Offline scoring. Separate explicit choices, citation coverage and execution results."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

from agent_system.subagents.rag_agent.citations import extract_source_ranges

from .prepare import OUT, ROOT, read_rows
from .run_benchmark import choice


def validate():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf8"))
    for name, digest in manifest["outputs"].items():
        if sha256((OUT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file {name}")
    rows = read_rows(OUT / "benchmark_1500.jsonl")
    split = {s: read_rows(OUT / f"{s}.jsonl") for s in ("dev", "test", "pilot", "lite_dev")}
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != 1500 or Counter(r["task"] for r in rows) != {"mcq": 480, "qa": 720, "repair": 300}:
        raise ValueError("Unexpected dataset size")
    if sorted(r["id"] for r in split["dev"] + split["test"]) != sorted(by_id):
        raise ValueError("Split mismatch")
    if any(r["split"] != "dev" or by_id.get(r["id"]) != r for r in split["pilot"]):
        raise ValueError("Pilot contains non-development rows")
    repos = [{r["repo"] for r in split[s] if r["task"] != "repair"} for s in ("dev", "test")]
    if repos[0] & repos[1]:
        raise ValueError("QA repository overlap")
    labels = read_rows(OUT / "labels.jsonl")
    all_rows = rows + split["lite_dev"]
    if sorted(x["id"] for x in labels) != sorted(r["id"] for r in all_rows):
        raise ValueError("Missing labels")
    if any(set(r) & {"patch", "test_patch", "code", "chunks", "answer", "correct_answer", "paths"}
           for r in all_rows):
        raise ValueError("Label in model data")
    return by_id, {r["id"]: r for r in labels}


def score_mcq(row, label, output):
    answer = output.get("answer", "")
    predicted = choice(answer)
    cited = {path for path, _, _ in extract_source_ranges(answer)}
    paths = set(label["paths"])
    complete = output.get("usage_complete") and all(
        isinstance(output.get(k), int) for k in ("prompt_tokens", "completion_tokens"))
    return dict(id=row["id"], repo=row["repo"], category=row["category"], expected=label["answer"],
                predicted=predicted, correct=bool(output.get("status") == "completed" and predicted == label["answer"]),
                status=output.get("status", output.get("error", "unknown")), fusion=output.get("fusion"),
                cited_file_recall=len(cited & paths) / len(paths) if paths else None,
                grounded=output.get("grounded", False), calls=output.get("calls"), seconds=output["seconds"],
                prompt_tokens=output.get("prompt_tokens") if complete else None,
                completion_tokens=output.get("completion_tokens") if complete else None)


def summary(scores):
    times = sorted(s["seconds"] for s in scores)
    used = [s for s in scores if s["prompt_tokens"] is not None]
    recall = [s["cited_file_recall"] for s in scores if s["cited_file_recall"] is not None]
    return dict(n=len(scores), correct=sum(s["correct"] for s in scores),
                accuracy=round(statistics.mean(s["correct"] for s in scores), 4),
                no_choice=sum(not s["predicted"] for s in scores), status=Counter(s["status"] for s in scores),
                fusion=Counter(str(s["fusion"]) for s in scores), cited_file_recall=round(statistics.mean(recall), 4) if recall else None,
                p50_s=round(statistics.median(times), 3), p95_s=times[math.ceil(.95 * len(times)) - 1],
                mean_s=round(statistics.mean(times), 3), total_s=round(sum(times), 3),
                calls=sum(s["calls"] or 0 for s in scores), usage_n=len(used),
                prompt=sum(s["prompt_tokens"] for s in used), completion=sum(s["completion_tokens"] for s in used))


def score_repairs(rows, report):
    # Report from SWE-bench run_evaluation, never compare patch text with the reference patch.
    resolved = set(report["resolved_ids"])
    ids = {row["id"] for row in rows if row["task"] == "repair"}
    if not ids or not resolved <= ids:
        raise ValueError("Invalid SWE-bench report")
    return {"n": len(ids), "resolved": len(resolved), "resolved_rate": len(resolved) / len(ids)}


def review_qa(cases, labels, predictions, path):
    """Prepare a human review sheet and aggregate only completed binary ratings."""
    columns = ("correct", "complete", "supported")
    expected = {p["id"] for p in predictions}
    if not path.exists():
        with path.open("x", encoding="utf8") as stream:
            for p in predictions:
                uid = p["id"]
                row = dict(id=uid, question=cases[uid]["question"], reference=labels[uid]["answer"],
                           response=p.get("answer", ""), **dict.fromkeys(columns))
                print(json.dumps(row, ensure_ascii=False), file=stream)
        return {"pending": len(predictions)}
    ratings = read_rows(path)
    if len(ratings) != len(expected) or {r["id"] for r in ratings} != expected:
        raise ValueError("Review IDs do not match predictions")
    answers = {p["id"]: p.get("answer", "") for p in predictions}
    if any(r["response"] != answers[r["id"]] for r in ratings):
        raise ValueError("Predictions changed since review")
    pending = sum(any(r[k] is None for k in columns) for r in ratings)
    if pending:
        return {"pending": pending}
    if any(r[k] not in (0, 1) for r in ratings for k in columns):
        raise ValueError("Use binary scores")
    return {k: statistics.mean(r[k] for r in ratings) for k in columns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/pilot.jsonl")
    parser.add_argument("--repair-report", type=Path)
    args = parser.parse_args()
    cases, labels = validate()
    if args.repair_report:
        print(score_repairs(cases.values(), json.loads(args.repair_report.read_text(encoding="utf8"))))
        return
    predictions = read_rows(args.predictions)
    if not predictions or len({p["id"] for p in predictions}) != len(predictions):
        raise ValueError("Empty or duplicated predictions")
    if all(cases[p["id"]]["task"] == "qa" for p in predictions):
        print(review_qa(cases, labels, predictions, args.predictions.with_suffix(".review.jsonl")))
        return
    scored = []
    for pred in predictions:
        uid = pred["id"]
        if cases[uid]["task"] != "mcq":
            raise ValueError("Use human review for open-ended QA")
        scored.append(score_mcq(cases[uid], labels[uid], pred))
    result = {"overall": summary(scored)}
    for key in ("repo", "category", "fusion"):
        for value in sorted({r[key] for r in scored}, key=str):
            result[f"{key}/{value}"] = summary([r for r in scored if r[key] == value])
    with args.predictions.with_suffix(".csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    args.predictions.with_suffix(".summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["overall"])


if __name__ == "__main__":
    main()
