from unittest.mock import Mock

import pytest

from agent_system.subagents.rag_agent.adaptive import question_stem, rerank_symbols
from agent_system.subagents.rag_agent.indexer import IncrementalIndexer
from agent_system.subagents.rag_agent.repository_qa import RepositoryReader
from benchmarks.compare_p0 import coverage

QUESTION = "What calls send_data?\nA) all\nB) none\nC) foo\nD) bar"


def test_only_complete_options_are_filtered():
    assert question_stem(QUESTION) == "What calls send_data?"
    for text in [QUESTION[:-3], QUESTION.replace("C)", "A)"), "A) foo", "hello"]:
        assert question_stem(text) == text


@pytest.mark.parametrize("strategy,flag,active", [
    ("adaptive", "0", False), ("adaptive", "1", True), ("full", "1", False), ("bounded", "1", False)
])
def test_opt_in(monkeypatch, strategy, flag, active):
    monkeypatch.setenv("RAG_STRATEGY", strategy)
    monkeypatch.setenv("RAG_P0", flag)
    monkeypatch.setenv("RAG_P1", "1")
    reader = RepositoryReader(None, Mock(), QUESTION, [], 5)
    assert reader.p1 is active
    assert reader.search_query == (question_stem(QUESTION) if active else QUESTION)
    assert "A) all" in reader.question


def test_verified_linked_passages(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "adaptive")
    monkeypatch.setenv("RAG_P0", "1")
    monkeypatch.setenv("RAG_P1", "1")
    (tmp_path / "lib.py").write_text("def send_data():\n    pass\n")
    caller = tmp_path / "other.py"
    caller.write_text("def main():\n    send_data()\n")
    index = IncrementalIndexer()
    index.index_repo(tmp_path)
    reader = RepositoryReader(None, Mock(), QUESTION, [], 5)
    selected = list(reader._verified_blocks(index, tmp_path, "lib.py"))
    spans = [("other.py", 1, 2), ("lib.py", 1, 2)]
    assert rerank_symbols(index, "send_data", spans) == spans[::-1]
    expanded = reader._linked_passages(index, tmp_path, selected)
    assert len(expanded) == 2
    assert reader._linked_passages(index, tmp_path, expanded) == expanded
    reader.budget = selected[0].size
    assert reader._linked_passages(index, tmp_path, selected) == selected
    reader.budget = 24000
    caller.write_text("changed")
    with pytest.raises(ValueError, match="Source changed"):
        reader._linked_passages(index, tmp_path, selected)


def test_gold_line_coverage_counts_overlaps_once():
    assert coverage([("a", 1, 2), ("a", 2, 3)], [("a", 1, 4), ("b", 1, 1)]) == 0.375


def test_dev_queue_rejects_missing_or_duplicate_cases():
    from benchmarks.dev_run import dev_cases

    rows = [dict(id=str(i), task="qa" if i < 240 else "mcq", split="dev") for i in range(400)]
    assert dev_cases(rows + [dict(split="test")]) == rows
    with pytest.raises(ValueError):
        dev_cases(rows[:-1])
    with pytest.raises(ValueError):
        dev_cases(rows[:-1] + [rows[-2]])


def test_dev_jobs_submitted_before_waiting_without_baseline(tmp_path, monkeypatch):
    from benchmarks import dev_run

    from unittest.mock import MagicMock

    pool = MagicMock()
    monkeypatch.setattr(dev_run, "ProcessPoolExecutor", Mock(return_value=pool))
    submit = pool.__enter__.return_value.submit
    job = submit.return_value

    def result():
        assert submit.call_count == 2
        return True

    job.result.side_effect = result
    dev_run.run_parallel(tmp_path, [], "rev")
    assert [call.args[1] for call in submit.call_args_list] == ["V1", "V2"]
    assert job.result.call_count == 2


@pytest.mark.parametrize("version", ["V1", "V2"])
def test_dev_version_ranks_and_limits_context(version, monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_VERSION", version)
    monkeypatch.setenv("RAG_STRATEGY", "adaptive")
    (tmp_path / "lib.py").write_text("def send_data():\n    return 1\n\ndef other():\n    return 2\n")
    index = IncrementalIndexer()
    index.index_repo(tmp_path)
    reader = RepositoryReader(None, Mock(), QUESTION, [], 5)
    blocks = reader._selected(index, tmp_path)
    assert reader.p1 == (version == "V2")
    assert reader.search_query == question_stem(QUESTION)
    assert "send_data" in blocks[0].text and "other" not in blocks[0].text
    assert sum(b.size for b in blocks) <= 18000


def test_versioned_resume(tmp_path, monkeypatch):
    from benchmarks import dev_run

    monkeypatch.setattr(dev_run, "RESULTS", tmp_path)
    monkeypatch.setattr(dev_run, "verify_model", Mock())
    predict = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(dev_run, "run_row", predict)
    for key in ("RAG_VERSION", "RAG_P0", "RAG_P1", "RAG_LIVE_DENSE", "TRACE_DIR"):
        monkeypatch.setenv(key, "")
    rows = [dict(id="one", repo="flask", task="mcq", split="dev")]
    assert dev_run.run_version("V1", rows, "rev")
    assert dev_run.run_version("V1", rows, "rev")
    assert predict.call_count == 1
    with pytest.raises(ValueError):
        dev_run.run_version("V1", rows, "other")
