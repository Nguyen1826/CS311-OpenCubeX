"""Select candidate line ranges from the already screened live index."""

from __future__ import annotations

import re
from pathlib import Path

from .indexer import IncrementalIndexer
from .live_dense import Priority
from .overview import is_project_overview
from .retrieval import HybridRetriever

Span = tuple[str, int, int]


def question_stem(query: str) -> str:
    """Keep distractors out of search only for a complete labelled choice list."""
    parts = re.split(r"(?m)^[ \t]*([A-D])\)[ \t]+", query)
    if parts[1::2] == list("ABCD") and all(part.strip() for part in parts[::2]):
        return parts[0].strip()
    return query


def query_symbols(query: str) -> set[str]:
    words = set(re.findall(r"\b\w+\b", query))
    names = {w for w in words if "_" in w or re.search(r"[a-z][A-Z]", w)}
    names.update(re.findall(r"`(\w+)`", query))
    return names


def rerank_symbols(indexer: IncrementalIndexer, query: str, ranked: list[Span]) -> list[Span]:
    """Promote distinct named definitions, then references linking query symbols."""
    names = query_symbols(query)
    if not names:
        return ranked
    spans = set(ranked)
    scores = {}
    for chunk in indexer.all_chunks():
        span = chunk.file_path, chunk.start_line, chunk.end_line
        if span not in spans:
            continue
        symbol = chunk.symbol_name.split(".")[-1]
        definition = symbol if symbol in names and chunk.chunk_type in ("function", "class") else ""
        matches = names.intersection(re.findall(r"\w+", chunk.content))
        scores[span] = max(scores.get(span, (False, 0, "")), (bool(definition), len(matches), definition))
    ordered = sorted(ranked, key=lambda s: scores.get(s, (False, 0, ""))[:2], reverse=True)
    first = {}
    for span in ordered:
        name = scores.get(span, (False, 0, ""))[2]
        if name:
            first.setdefault(name, span)
    return list(dict.fromkeys([*first.values(), *ordered]))

# An answer about absence or repository-wide coverage requires the full reader.
_WIDE = re.compile(
    r"\b(overview|architecture|entire|every|all|absence|missing|not implemented|"
    r"audit|code\s+review|review\s+(?:this|the)\s+(?:repo|repository|codebase)|"
    r"(?:find|list|check|scan|detect|identify|any)\s+(?:any\s+|potential\s+)?(?:bugs?|issues?|defects?|vulnerabilit(?:y|ies)|problems?)|"
    r"bugs?\s+in\s+(?:this|the)\s+(?:repo|repository|codebase|project)|"
    r"tổng quan|kiến trúc|toàn bộ|tất cả|không có|không tồn tại|"
    r"(?:tìm|kiểm tra|rà soát|phát hiện)\s+(?:các\s+)?(?:lỗi|bug|vấn đề|lỗ hổng))\b",
    re.I,
)
_NEGATIVE = re.compile(
    r"\b(no evidence|no such|not found|not implemented|does not exist|"
    r"incomplete(?:\s+implementation)?|ends\s+abruptly|cut\s+off|truncated|"
    r"no\s+visible\b|not\s+(?:shown|provided|included|visible)|"
    r"provided\s+snippet|missing\s+(?:from|in)\s+the\s+(?:snippet|excerpt)|"
    r"không (?:tìm thấy|có bằng chứng|tồn tại|được triển khai|hiển thị)|"
    r"chưa đầy đủ|bị cắt)\b",
    re.I,
)


def needs_full_scan(query: str, root: Path) -> bool:
    return bool(_WIDE.search(query)) or is_project_overview(query, root)


def needs_more_evidence(answer: str) -> bool:
    return bool(_NEGATIVE.search(answer))


def direct_hits(indexer: IncrementalIndexer, query: str) -> list[Span]:
    """Match symbols and documented examples before fuzzy retrieval."""
    # A path like pkg/__init__.py must not promote every __init__ method
    # ahead of the explicitly named function. Match before truncating hits.
    text = query.casefold()
    symbol_text = re.sub(r"[\w./-]+\.py\b", " ", text)
    names = set(re.findall(r"\b\w+\b", symbol_text))
    names.difference_update({"is", "and", "in", "or", "with", "return", "from"})
    terms = {name for name in names if len(name) >= 3} - {
        "the", "and", "for", "how", "with", "does", "what", "where", "from", "this",
    }
    exact = []
    examples = []
    for chunk in indexer.all_chunks():
        if chunk.chunk_type == "markdown_section" and len(terms) >= 3:
            # A command and its flags usually appear on one line. A long
            # document that mentions the terms separately is weaker evidence.
            for offset, line in enumerate(chunk.content.splitlines()):
                hits = terms.intersection(re.findall(r"\w+", line.casefold()))
                if len(hits) >= max(3, len(terms) - 1):
                    line_no = chunk.start_line + offset
                    if line_no <= chunk.end_line:
                        examples.append((-len(hits), (chunk.file_path, line_no, line_no)))
        symbol = chunk.symbol_name.casefold()
        if chunk.chunk_type not in ("function", "class") or symbol.split(".")[-1] not in names:
            continue
        span = (chunk.file_path, chunk.start_line, chunk.end_line)
        exact.append((chunk.file_path.casefold() not in text, symbol not in symbol_text, span))
    return [span for _, span in sorted(examples)[:2]] + [span for _, _, span in sorted(exact)]


def candidates(indexer: IncrementalIndexer, query: str, priority: Priority, limit: int, *, fuse: bool = False) -> list[Span]:
    """Prefer named definitions, then interleave dense and lexical hits.

    Lexical search remains available when the optional embedding service is down.
    Never accept paths from user text as source paths.
    """
    ranked = direct_hits(indexer, query)
    hits = HybridRetriever(indexer).retrieve(query, top_k=limit)
    lexical = [(h.chunk.file_path, h.chunk.start_line, h.chunk.end_line) for h in hits]
    dense = [(path, lo, hi) for path, spans in priority.items() for lo, hi in spans]
    if fuse:
        # Avoid double voting for direct hits also used as reader hints.
        direct = set(ranked)
        scores = {}
        for source in (ranked, lexical, [s for s in dense if s not in direct]):
            for rank, span in enumerate(dict.fromkeys(source), 1):
                scores[span] = scores.get(span, 0.0) + 1 / (60 + rank)
        return sorted(scores, key=lambda span: (-scores[span], span))[:limit]
    for i in range(max(len(dense), len(lexical))):
        ranked.extend(dense[i:i + 1])
        ranked.extend(lexical[i:i + 1])
    return list(dict.fromkeys(ranked))[:limit]


def focused_hits(indexer: IncrementalIndexer, query: str) -> list[Span]:
    """Prioritize command examples and qualified methods over homonyms."""
    direct = direct_hits(indexer, query)
    examples = [span for span in direct if span[1] == span[2] and span[0].lower().endswith((".md", ".mdx"))]
    if examples and re.search(r"\b(run|command|cli|shell|chạy|lệnh)\b|--\w", query, re.I):
        return examples
    words = set(re.findall(r"\w+(?:\.\w+)*", query.casefold()))
    qualified = {w for w in words if "." in w}
    methods = []
    for chunk in indexer.all_chunks():
        if chunk.chunk_type != "function":
            continue
        name = chunk.symbol_name.casefold()
        if "." in name and any(w == name or w.endswith("." + name) for w in qualified):
            methods.append((chunk.file_path, chunk.start_line, chunk.end_line))
    return list(dict.fromkeys(methods + direct))


def targeted_lines(text: str, query_terms: set[str]) -> list[tuple[int, int]]:
    """Rank matching lines locally. Never turn a missing word into proof of absence."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        matches = query_terms.intersection(re.findall(r"\w+", line.casefold()))
        if matches:
            hits.append((len(matches), number))
    return hits
