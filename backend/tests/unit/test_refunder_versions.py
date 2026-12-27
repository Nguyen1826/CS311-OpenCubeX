from unittest.mock import patch

import pytest

from agent_system.core.llm.client import FakeLLM
from agent_system.subagents.rag_agent import agent, query_codebase
from agent_system.subagents.rag_agent.repository_qa import Evidence, NOT_FOUND_MESSAGE
from evals.refunder_versions import numeric_limits, reader_for, rerank


def test_only_literal_generation_limits_are_annotated():
    source = """call(max_tokens=420, api_key=345, token=123)
call(max_tokens=variable)
call(max_tokens='secret')
call(max_output_tokens=200)
call(max_tokens=True)
call(max_tokens=-2)
"""
    assert numeric_limits(source) == {1: 420, 4: 200}


def test_reranking_preserves_multiple_functions():
    blocks = [Evidence(str(i), (("a.py", i, i),), True) for i in range(1, 7)]
    blocks.append(Evidence("receipt", (("b.py", 1, 1),), True))
    first = rerank(blocks, [("a.py", 1, 6), ("b.py", 1, 4)], "receipt", 2)
    assert [item.ranges[0][0] for item in first] == ["a.py", "b.py"]


@pytest.fixture
def run_query(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_STRATEGY", "adaptive")
    monkeypatch.setenv("RAG_LIVE_DENSE", "0")
    (tmp_path / "a.py").write_text("def process_order():\n" + "    x = 1\n" * 85 + "    return x\n")
    memory = set()

    def run(version, query, replies):
        flags = []
        client = FakeLLM(replies)
        client.name = "qa-test"
        with patch.object(agent, "RepositoryReader", reader_for(version, memory, flags)):
            result = query_codebase(query, str(tmp_path), llm=client)
        return result, flags, client.call_count

    return run


def test_missing_identifier_rechecks_parts_before_abstention(run_query):
    result, flags, calls = run_query(3, "Where is kafka_cluster?", ["NO_EVIDENCE"])
    assert result["answer"] == NOT_FOUND_MESSAGE and calls == 0
    assert flags == ["rewrite", "local_abstain"]
    _, flags, calls = run_query(3, "Where is order_total?", ["NO_EVIDENCE"])
    assert "local_abstain" not in flags and calls > 0


def test_memory_learns_after_pass_only_and_never_replays_answers(run_query):
    query = "What does process_order return?"
    _, flags, count = run_query(5, query, ["Draft [S1]", "FAIL", "Updated [S1]"])
    assert flags == ["revise"] and count == 3
    _, flags, count = run_query(5, query, ["Updated [S1]", "PASS"])
    assert flags == ["verified"] and count == 2
    result, flags, count = run_query(5, query, ["Fresh [S1]", "PASS"])
    assert flags == ["reuse", "verified"] and count == 2
    assert "Fresh" in result["answer"]
