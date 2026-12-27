import urllib.request
from io import BytesIO

import pytest

from benchmarks import fetch_qa, run_benchmark
from benchmarks.evaluate import review_qa, score_mcq, score_repairs, summary
from benchmarks.prepare import fingerprint, near_duplicates, read_rows, write_rows
from benchmarks.run_benchmark import choice, prompt
from benchmarks import full_qa, lite
from benchmarks.report_b0 import aggregate


def test_resume_skips_pilot_and_rejects_double_count(tmp_path, monkeypatch):
    monkeypatch.setattr(full_qa, "OUT", tmp_path)
    monkeypatch.setattr(full_qa, "RESULTS", tmp_path)
    row = dict(id="pilot-id", repo="flask", split="dev", task="mcq")
    write_rows(tmp_path / "pilot.jsonl", [row])
    assert set(full_qa.previous([row])) == {"pilot-id"}
    write_rows(full_qa.result_path(row), [row])
    with pytest.raises(ValueError, match="repeated ID"):
        full_qa.previous([row])


def test_lite_uses_public_image_and_valid_revision():
    case = dict(id="psf__requests-1963", base_commit="a" * 40)
    assert lite.image_for(case) == "swebench/sweb.eval.x86_64.psf_1776_requests-1963:latest"
    for invalid in (dict(base_commit="HEAD"), dict(id="../test")):
        with pytest.raises(ValueError):
            lite.image_for({**case, **invalid})


def test_summary_keeps_blocked_rows_and_usage_denominator():
    result = aggregate([dict(status="blocked", seconds=1, calls=0),
                        dict(status="completed", seconds=3, calls=2, usage_complete=True,
                             prompt_tokens=9, completion_tokens=3)])
    assert (result["n"], result["usage_n"], result["tokens"], result["mean_s"]) == (2, 1, 12, 2)
    assert aggregate([])["mean_s"] is None


def test_redirects_do_not_replay_bearer_token(monkeypatch):
    monkeypatch.setattr(urllib.request, "_opener", None)
    run_benchmark.install_transport_guard()
    redirects = [h for h in urllib.request._opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    request = urllib.request.Request("https://model.invalid/v1", headers={"Authorization": "Bearer dummy"})
    assert len(redirects) == 1
    assert redirects[0].redirect_request(request, None, 302, "", {}, "https://other.invalid/") is None


def test_failed_provider_is_retryable_not_an_answer(monkeypatch, tmp_path):
    monkeypatch.setattr(run_benchmark, "repository", lambda row: tmp_path)
    trace = [{"step": "llm_call_failed", "error_type": "api_error"},
             {"step": "run_summary", "status": "failed"}]
    output = run_benchmark.run_row({"task": "qa", "question": "why?"}, lambda *_: {"trace": trace})
    assert output["error"] == "api_error"
    assert "answer" not in output
    assert output["calls"] == 0


def test_qa_revision_is_pinned(monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(fetch_qa, "urlopen", lambda *a, **kw: BytesIO(sha.encode()))
    url = "https://github.com/pallets/flask"
    assert fetch_qa.resolve_revision(url, sha[:7]) == sha
    with pytest.raises(ValueError, match="Revision mismatch"):
        fetch_qa.resolve_revision(url, "bbbbbbb")
    with pytest.raises(ValueError, match="Invalid GitHub target"):
        fetch_qa.resolve_revision("https://example.com/flask", sha)


@pytest.mark.parametrize(("text", "expected"), [
    ("Choice: C", "C"), ("Detailed reasoning.\n**Choice: B**", "B"),
    ("A class uses B", None), ("Choice: A\nChoice: C", None),
    ("No evidence", None), ("D) Example", "D"),
])
def test_extract_choice(text, expected):
    assert choice(text) == expected


def test_inputs_and_boundaries():
    row = dict(task="mcq", question="Example?", options=dict(zip("ABCD", "1234")),
               answer="GOLD", code="ORACLE", chunks=["SECRET"])
    text = prompt(row)
    assert "A) 1" in text and "D) 4" in text
    assert all(key not in text for key in ("GOLD", "ORACLE", "SECRET"))
    assert fingerprint("  One  TWO\n") == fingerprint("one two")
    with pytest.raises(ValueError):
        prompt({"task": "repair"})


def test_review_near_duplicates_across_splits_only():
    items = [
        dict(id="a", split="dev", question="How does Flask validate headers?"),
        dict(id="b", split="test", question="How does flask validate?"),
        dict(id="c", split="test", question="What is a session?"),
    ]
    assert near_duplicates(items) == [["a", "b", 0.8]]


def test_failures_count_and_missing_usage_is_not_zero():
    row = dict(id="one", repo="requests", category="dc")
    label = dict(answer="A", paths=["a.py", "b.py"])
    ok = score_mcq(row, label, dict(answer="Choice: A\na.py:L3", seconds=1, status="completed",
                                   usage_complete=True, prompt_tokens=20, completion_tokens=4))
    failed = score_mcq(row, label, dict(seconds=5, error="timeout"))
    assert failed["prompt_tokens"] is None
    assert ok["cited_file_recall"] == 0.5
    totals = summary([ok, failed])
    assert (totals["accuracy"], totals["usage_n"], totals["p95_s"]) == (0.5, 1, 5)


def test_repair_denominator_includes_missing_predictions():
    rows = [dict(task="repair", id=i) for i in ("x", "y")]
    assert score_repairs(rows, {"resolved_ids": ["y"]})["resolved_rate"] == 0.5
    with pytest.raises(ValueError):
        score_repairs(rows, {"resolved_ids": ["other"]})


def test_qa_review_requires_complete_labels(tmp_path):
    path = tmp_path / "review.jsonl"
    args = ({"a": {"question": "q"}}, {"a": {"answer": "ref"}}, [{"id": "a", "answer": "ans"}], path)
    assert review_qa(*args) == {"pending": 1}
    rows = read_rows(path)
    rows[0].update(correct=1, complete=0, supported=1)
    write_rows(path, rows)
    assert review_qa(*args)["complete"] == 0
    rows[0]["response"] = "edited"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        review_qa(*args)
