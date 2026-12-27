from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from benchmarks import parallel_b0 as runner


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.qa, "RESULTS", tmp_path)
    monkeypatch.setattr(runner.qa, "PROGRESS", tmp_path / "progress.json")
    monkeypatch.setattr(runner.qa, "verify_model", Mock())
    monkeypatch.setattr(runner.time, "sleep", Mock())
    return [dict(id=str(i), split="dev", task="qa", repo="a") for i in range(5)]


def completed():
    return dict(status="completed", seconds=1)


def test_resume_and_retry(harness, monkeypatch):
    done = {"0": completed()}
    calls = []

    def predict(row):
        calls.append(row["id"])
        if row["id"] == "1" and calls.count("1") == 1:
            return dict(error="api_error")
        return completed()

    monkeypatch.setattr(runner, "predict", predict)
    with ThreadPoolExecutor(2) as pool:
        runner.schedule(harness, done, pool)
    saved = runner.qa.read_rows(runner.qa.result_path(harness[0]))
    assert sorted(item["id"] for item in saved) == ["1", "2", "3", "4"]
    assert "0" not in calls
    retry = next(item for item in saved if item["id"] == "1")
    assert retry["worker_limit"] == retry["retry"] == 1
    runner.time.sleep.assert_called_once_with(60)


def test_pause_before_launch(harness):
    (runner.qa.RESULTS / "pause").touch()
    pool = Mock()
    runner.schedule(harness, {}, pool)
    pool.submit.assert_not_called()


def test_retry_after(harness):
    runner.qa.verify_model.side_effect = [
        HTTPError("https://example.org", 429, "", {"Retry-After": "125"}, None), None
    ]
    runner.check_provider()
    runner.time.sleep.assert_called_once_with(125)


def test_error_preserves_other_result(harness, monkeypatch):
    monkeypatch.setattr(runner, "predict", lambda r: completed() if r["id"] == "1" else dict(error="bad"))
    done = {}
    with ThreadPoolExecutor(2) as pool, pytest.raises(RuntimeError):
        runner.schedule(harness[:2], done, pool)
    assert list(done) == ["1"]
