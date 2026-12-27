"""Measure repository QA on the bundled sample only. Live calls require --live."""
import argparse
import json
import os
import re
from pathlib import Path

from evals.uc02_adaptive import measure

ROOT = Path(__file__).resolve().parents[1] / "tests/fixtures/sample_repo"
CASES = (
    ("divide", "What exception does divide raise for a zero divisor?",
     "calculator.py", 25, r"ZeroDivisionError"),
    ("role", "What does assign_role return for a missing user?",
     "user_service.py", 59, r"\bFalse\b"),
    ("both", "Compare the exceptions from divide by zero and create_user with invalid email.",
     "calculator.py", 25, r"ZeroDivisionError.*ValueError|ValueError.*ZeroDivisionError"),
)
EMPTY = ("empty", "What does calculate_total return for an empty list?",
         "calculator.py", 35, r"\b0(?:\.0)?\b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--empty-only", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--mode", choices=("full", "adaptive", "bounded"), default="full")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    os.environ["RAG_LIVE_DENSE"] = "0"
    for run in range(args.repeat):
        for name, query, path, line, pattern in ((EMPTY,) if args.empty_only else CASES):
            evidence = [dict(path=path, start_line=line, end_line=line)]
            if name == "both":
                evidence.append(dict(path="user_service.py", start_line=32, end_line=32))
            case = dict(id=name, query=query, category="sample", evidence=evidence)
            row = measure(case, ROOT, args.mode, args.live)
            answer = row.pop("answer")
            if args.live:
                row["passed"] = bool(row["passed"] and re.search(pattern, answer, re.I | re.S))
            print(json.dumps(dict(run=run + 1, **row)), flush=True)


if __name__ == "__main__":
    main()
