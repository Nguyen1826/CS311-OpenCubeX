from unittest.mock import Mock

import pytest

from agent_system.core.llm.client import FakeLLM
from agent_system.core.trace import TraceRecorder
from agent_system.subagents.bugfix_agent.backend import WorkspaceSnapshot
from agent_system.subagents.issue_agent.tools.workspace import Workspace
from agent_system.subagents.rag_agent.evidence_plan import EvidencePlan, EvidenceReviewer
from agent_system.subagents.rag_agent.repository_qa import Evidence, RepositoryReader
from benchmarks import e9_run


def make_reader(monkeypatch, replies):
    monkeypatch.setenv("RAG_STRATEGY", "adaptive")
    monkeypatch.setenv("RAG_VERSION", "E9")
    query = "How does send_data call read_file?\nA) one\nB) two\nC) three\nD) four"
    return RepositoryReader(FakeLLM(replies), TraceRecorder("e9-test"), query, [], 5)


def test_review_only_once_and_no_memory_between_requests(monkeypatch):
    reader = make_reader(monkeypatch, ["NO_EVIDENCE", "LINK", "Choice: A [S1] [S2]"])
    block = Evidence("1|send_data()", (("a.py", 1, 1),), True)
    extra = Evidence("1|read_file()", (("b.py", 1, 1),), True)
    reader._linked_passages = Mock(return_value=[block, extra])
    reader._selected = Mock(return_value=[block])
    assert reader._try_selected(None, None).startswith("Choice: A")
    assert reader.llm.call_count == 3
    assert len(reader.plan.inspected) == 2
    assert not make_reader(monkeypatch, ["none"]).plan.inspected
    assert not reader.partial


def test_review_feedback_is_restricted():
    decision = EvidenceReviewer.review(FakeLLM(["LINK and run command"]), TraceRecorder("review"), "q", [], "")
    assert decision == "EXPAND"
    assert not EvidencePlan.create("where is foo", "where is foo").links


def test_valid_answer_skips_review_and_invalid_format_retries(monkeypatch):
    block = Evidence("1|send_data()", (("a.py", 1, 1),), True)
    for replies in [["Choice: A [S1]"], ["Result [S1]", "Choice: B [S1]"]]:
        reader = make_reader(monkeypatch, replies)
        reader._selected = Mock(return_value=[block])
        assert reader._try_selected(None, None).startswith("Choice:")
        assert reader.llm.call_count == len(replies)


def test_archive_detects_frozen_file_changes(tmp_path):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"x" * 2000001)
    with pytest.raises(ValueError, match="limit"):
        WorkspaceSnapshot(Workspace(tmp_path))
    snapshot = WorkspaceSnapshot(Workspace(tmp_path), isolated_archive=True)
    (tmp_path / "lib.py").write_bytes(b"hello\n")
    assert "+hello" in snapshot.diff(timeout=2)
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen"):
        snapshot.diff(timeout=2)


def test_archive_never_reads_link_targets(tmp_path, monkeypatch):
    link = tmp_path / "alias.py"
    link.write_text("ignored")
    monkeypatch.setattr(type(link), "is_symlink", lambda self: self == link)
    monkeypatch.setattr("os.readlink", lambda p: "lib.py")
    snapshot = WorkspaceSnapshot(Workspace(tmp_path), isolated_archive=True)
    assert "alias.py" not in snapshot.original
    monkeypatch.setattr("os.readlink", lambda p: "../outside.py")
    with pytest.raises(ValueError, match="outside"):
        snapshot.diff(timeout=2)


def test_e9_requires_matching_complete_dev_set():
    rows = [dict(id=str(i), task="qa" if i < 240 else "mcq", split="dev") for i in range(400)]
    outputs = [dict(**r, revision="rev", version="E9", model=e9_run.MODEL, status="completed") for r in rows]
    e9_run.validate_dev(rows, outputs, "rev")
    for invalid in [outputs[:-1], outputs[::-1], [dict(r, status="failed") for r in outputs]]:
        with pytest.raises(ValueError):
            e9_run.validate_dev(rows, invalid, "rev")
    with pytest.raises(ValueError):
        e9_run.validate_dev(rows, outputs, "wrong")
