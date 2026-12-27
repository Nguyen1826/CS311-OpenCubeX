"""Summarize only saved B0 predictions. No model calls or changes to running jobs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import statistics
import time

from .evaluate import score_mcq, summary, validate
from .full_qa import RESULTS, cases, previous
from .prepare import read_rows


def aggregate(items):
    measured = [v for v in items if v.get("usage_complete")]
    return dict(n=len(items), status=Counter(v.get("status") for v in items),
                usage_n=len(measured), calls=sum(v.get("calls", 0) for v in items),
                tokens=sum(v["prompt_tokens"] + v["completion_tokens"] for v in measured),
                mean_s=round(statistics.mean(v["seconds"] for v in items), 3) if items else None)


def build_report():
    by_id, labels = validate()
    done = previous(cases())
    path = RESULTS / "lite/outcomes.jsonl"
    repairs = read_rows(path) if path.exists() else []
    if len({r["id"] for r in repairs}) != len(repairs) or any(
            by_id[r["id"]]["task"] != "repair" for r in repairs):
        raise ValueError("Duplicate or unexpected repair ID")
    totals = aggregate([*done.values(), *repairs])
    report = dict(updated=datetime.now(timezone.utc).isoformat(), total=1500, recorded=totals)
    for split in ("dev", "test"):
        for task in ("qa", "mcq"):
            group = [v for k, v in done.items() if by_id[k]["split"] == split and by_id[k]["task"] == task]
            metrics = aggregate(group)
            if task == "mcq" and group:
                metrics.update(summary([score_mcq(by_id[v["id"]], labels[v["id"]], v) for v in group]))
            elif task == "qa":
                metrics["with_citations"] = sum(v["grounded"] for v in group)
                metrics["manual_review"] = "pending"
            report[f"{split}_{task}"] = metrics
    report["test_repair"] = dict(**aggregate(repairs), with_patch=sum(r["has_patch"] for r in repairs),
                                 resolved=sum(r["resolved"] for r in repairs))
    return report


def display(report):
    total = report["recorded"]
    lines = ["# B0 · Gemma 4 26B", "", f"Cập nhật lúc {report['updated']} (UTC).",
             "", f"Đã ghi {total['n']}/1.500 lượt, gồm 60 câu pilot khi dùng dữ liệu hiện có.",
             f"Tổng token có usage đầy đủ là {total['tokens']:,} trên {total['usage_n']} lượt.",
             "Số lượt đã ghi bao gồm lượt thất bại. Kết quả còn thay đổi khi benchmark chạy.",
             "", "| Nhóm | Đã ghi | Kết quả trên các lượt đã ghi |",
             "|---|---:|---|"]
    for key, title, target in [("dev_mcq", "Trắc nghiệm dev", 160), ("dev_qa", "Hỏi đáp dev", 240),
                               ("test_mcq", "Trắc nghiệm test", 320), ("test_qa", "Hỏi đáp test", 480),
                               ("test_repair", "Sửa lỗi Lite", 300)]:
        group = report[key]
        if not group["n"]:
            info = "Chưa có kết quả"
        elif key.endswith("mcq"):
            info = f"{group['correct']} đúng ({group['accuracy']:.2%}), {group['no_choice']} thiếu nhãn"
        elif key.endswith("qa"):
            info = f"{group['with_citations']} lượt có trích dẫn, chờ chấm nội dung"
        else:
            info = f"{group['with_patch']} patch, {group['resolved']} bài được giải quyết"
        lines.append(f"| {title} | {group['n']}/{target} | {info} |")
    lines.extend(["", "[Chi tiết](b0-summary.json) · [Tiến trình QA](b0-progress.json) · [Tiến trình sửa lỗi](lite/progress.json)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            report = build_report()
            for name, text in (("b0-summary.json", json.dumps(report, indent=2)),
                               ("progress.md", display(report))):
                path = RESULTS / name
                tmp = path.with_suffix(".new")
                tmp.write_text(text, encoding="utf8")
                tmp.replace(path)
            if not args.watch:
                print(report["recorded"])
                return
            states = [json.loads(path.read_text(encoding="utf8")) for path in
                      (RESULTS / "b0-progress.json", RESULTS / "lite/progress.json")]
            if report["recorded"]["n"] == 1500 or all(s["state"] != "running" for s in states):
                return
        except (PermissionError, json.JSONDecodeError):
            if not args.watch:
                raise
        time.sleep(60)


if __name__ == "__main__":
    main()
