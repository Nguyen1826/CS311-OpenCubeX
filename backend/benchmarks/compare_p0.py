"""Compare development retrieval and matched live predictions without calling an LLM."""
import csv
import os
from collections import defaultdict
from statistics import mean
from unittest.mock import Mock, patch

from agent_system.subagents.rag_agent.adaptive import direct_hits, needs_full_scan
from agent_system.subagents.rag_agent.indexer import IncrementalIndexer
from agent_system.subagents.rag_agent.repository_qa import RepositoryReader

from .evaluate import score_mcq, summary, validate
from .prepare import OUT, ROOT, read_rows, read_zip
from .run_benchmark import prompt, repository

REPORT = ROOT.parents[1] / "docs/optimization"


def chunk_ranges(repo):
    groups = defaultdict(list)
    for item in read_zip(repo):
        if item["path"].endswith(".py"):
            groups[item["path"]].append((item["order_in_file"], item["content"], item["id"]))
    ranges = {}
    for path, pieces in groups.items():
        text = "\n\n".join(content for _, content, _ in sorted(pieces))
        if (ROOT / "repos" / repo / path).read_bytes() != text.encode():
            raise ValueError(f"Corpus mismatch in {path}")
        start = 1
        for _, content, uid in sorted(pieces):
            end = start + content.count("\n")
            ranges[uid] = path, start, end
            start = end + 2
    return ranges


def coverage(passages, gold):
    """Mean fraction of lines covered per gold chunk, ignoring duplicate lines."""
    covered = defaultdict(set)
    for path, start, end in passages:
        covered[path].update(range(start, end + 1))
    return mean(len(covered[path].intersection(range(lo, hi + 1))) / (hi - lo + 1)
                for path, lo, hi in gold)


def select(row, index, variant):
    with patch.dict(os.environ, RAG_STRATEGY="adaptive", RAG_VERSION=variant if variant in ("V1", "V2") else "",
                    RAG_P0=str(int(variant == "P0")), RAG_P1="0"):
        reader = RepositoryReader(None, Mock(), prompt(row), [], 5)
    for path, lo, hi in direct_hits(index, reader.search_query)[:5]:
        reader.priority.setdefault(path, []).append((lo, hi))
    root = repository(row)
    return reader._selected(index, root), needs_full_scan(reader.search_stem, root)


def write_csv(name, rows):
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    _, labels = validate()
    rows = read_rows(OUT / "pilot.jsonl")
    questions = read_zip("mcq_dataset")
    indexes, ranges = {}, {}
    results = []
    for row in rows:
        repo = row["repo"]
        if repo not in indexes:
            ranges[repo] = chunk_ranges(repo)
            indexes[repo] = IncrementalIndexer()
            indexes[repo].index_repo(repository(row))
        for variant in ("B0", "P0", "V1"):
            blocks, wide = select(row, indexes[repo], variant)
            chunks = questions[int(row["id"].split("-")[1])]["chunks"]
            gold = [ranges[repo][c["id"]] for c in chunks]
            spans = [b.ranges[0] for b in blocks]
            results.append(dict(id=row["id"], repo=repo, variant=variant, bypass=wide,
                                line_coverage_5=round(coverage(spans[:5], gold), 6),
                                line_coverage_all=round(coverage(spans, gold), 6),
                                context_bytes=sum(b.size for b in blocks)))
    write_csv("retrieval.csv", results)
    for variant in ("B0", "P0", "V1"):
        group = [r for r in results if r["variant"] == variant]
        print(variant, {k: mean(r[k] for r in group) for k in list(group[0])[3:]})
    base = ROOT / "results"
    if (base / "p0/pilot.jsonl").exists():
        live = []
        folders = {"B0": base, "P0": base / "p0"}
        if (base / "p0_p1/pilot.jsonl").exists():
            folders["P0+P1"] = base / "p0_p1"
        outputs = [{r["id"]: r for r in read_rows(folder / "pilot.jsonl")}
                   for folder in folders.values()]
        for variant, predictions in zip(folders, outputs):
            scores = [score_mcq(row, labels[row["id"]], predictions[row["id"]])
                      for row in rows if all(row["id"] in out for out in outputs)]
            if scores:
                print(variant, summary(scores))
                live.extend(dict(variant=variant, **s) for s in scores)
        if live:
            write_csv("live.csv", live)


if __name__ == "__main__":
    main()
