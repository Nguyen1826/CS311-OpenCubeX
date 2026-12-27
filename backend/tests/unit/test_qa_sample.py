import json
import sys

import pytest

from evals import qa_sample


@pytest.mark.parametrize("mode", ["full", "adaptive"])
def test_sample_coverage_offline(mode, monkeypatch, capsys):
    monkeypatch.setenv("RAG_STRATEGY", mode)
    monkeypatch.setenv("RAG_LIVE_DENSE", "0")
    monkeypatch.setattr(sys, "argv", ["qa_sample", "--mode", mode])
    qa_sample.main()
    sys.argv.append("--empty-only")
    qa_sample.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["id"] for row in rows] == ["divide", "role", "both", "empty"]
    assert all(row["passed"] and not row["live"] for row in rows)
    assert all("answer" not in row and row["prompt"] is None for row in rows)


def test_reject_nonpositive_repeat(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qa_sample", "--live", "--repeat", "0"])
    with pytest.raises(SystemExit) as error:
        qa_sample.main()
    assert error.value.code == 2
