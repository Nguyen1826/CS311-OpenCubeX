"""Build a fixed sample and separate scorer-only labels. Run with python -m benchmarks.prepare."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
import re
from zipfile import ZipFile

from .download import MCQ_REPOS, RAW, REPOS, ROOT, URLS

OUT = ROOT / "datasets/processed"
SEED = 20261224
DEV = {"requests", "flask", "pytest", "pylint", "conan"}
PILOT = ("flask", "requests")


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fingerprint(prompt):
    return " ".join(prompt.casefold().split())


def near_duplicates(rows, threshold=0.8):
    """Flag substantial token overlap for manual review without dropping official cases."""
    groups = defaultdict(list)
    for row in rows:
        terms = set(re.findall(r"\w+", row["question"].casefold()))
        groups[row["split"]].append((row["id"], terms))
    found = []
    for left, a in groups["dev"]:
        for right, b in groups["test"]:
            if min(len(a), len(b)) < threshold * max(len(a), len(b)):
                continue
            score = len(a & b) / max(1, len(a | b))
            if score >= threshold:
                found.append([left, right, score])
    return found


def read_zip(name):
    with ZipFile(RAW / ("mcq.zip" if name == "mcq_dataset" else f"{name}.zip")) as z:
        return json.loads(z.read(f"{name}.json"))


def corpus(repo):
    # Reconstruct the public chunk corpus, never the per-question oracle excerpts.
    files = defaultdict(list)
    for chunk in read_zip(repo):
        path = chunk["path"]
        if not path.endswith(".py"):
            continue
        if any(part in ("", ".", "..") for part in path.split("/")) or ":" in path or "\\" in path:
            raise ValueError("Unsafe corpus path")
        files[path].append((chunk["order_in_file"], chunk["content"]))
    root = ROOT / "repos" / repo
    for path, pieces in files.items():
        target = root / path
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("Outside corpus")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = "\n\n".join(text for _, text in sorted(pieces)).encode()
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
    if set(files) != {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}:
        raise ValueError(f"Unexpected files in {root}")
    return len(files)


def build():
    import pyarrow.parquet as pq

    OUT.mkdir(exist_ok=True, parents=True)
    rows, labels, pilot = [], [], []
    seen = set()

    def add(uid, task, repo, question, label, split=None, **extra):
        key = fingerprint(question)
        if not key or key in seen:
            raise ValueError(f"Missing or duplicate prompt: {uid}")
        seen.add(key)
        rows.append(dict(id=uid, task=task, repo=repo, question=question,
                         split=split or ("dev" if repo in DEV else "test"), **extra))
        labels.append(dict(id=uid, **label))

    versions = {}
    for line in (RAW / "repo_commit.txt").read_text(encoding="utf8").splitlines():
        if line.strip():
            url, revision = line.split()
            versions[url.split("/")[-1]] = dict(url=url, base_commit=revision)
    for repo in REPOS:
        data = read_rows(RAW / f"{repo}.jsonl")
        if len(data) != 48:
            raise ValueError(repo)
        for i, item in enumerate(data):
            add(f"qa-{repo}-{i:02}", "qa", repo, item["question"], {"answer": item["answer"]},
                **versions[repo])

    groups = defaultdict(list)
    questions = read_zip("mcq_dataset")
    for i, item in enumerate(questions):
        groups[item["repo"].split("/")[-1], item["category"]].append((i, item))
    rng = random.Random(SEED)
    for (repo, category), group in sorted(groups.items()):
        rng.shuffle(group)
        count = 0
        for i, item in group:
            if not item["chunks"] or any(not c["path"].endswith(".py") for c in item["chunks"]):
                continue
            if fingerprint(item["question"]) in seen or set(item["options"]) != set("ABCD"):
                continue
            if item["correct_answer"] not in item["options"] or len(set(item["options"].values())) != 4:
                continue
            add(f"mcq-{i:04}", "mcq", repo, item["question"],
                dict(answer=item["correct_answer"], paths=sorted({c["path"] for c in item["chunks"]})),
                options=item["options"], category=category)
            count += 1
            if repo in PILOT and count <= 15:
                pilot.append(rows[-1])
            if count == 20:
                break
        if count != 20:
            raise ValueError((repo, category))

    for split in ("test", "dev"):
        for item in pq.read_table(RAW / f"{split}.parquet").to_pylist():
            add(item["instance_id"], "repair", item["repo"], item["problem_statement"],
                {key: item[key] for key in ("patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS")},
                split="test" if split == "test" else "lite_dev", base_commit=item["base_commit"])

    main = [r for r in rows if r["split"] != "lite_dev"]
    counts = Counter(r["split"] for r in rows)
    if counts != {"dev": 400, "test": 1100, "lite_dev": 23} or len(pilot) != 60:
        raise ValueError(counts)
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate id")
    rng.shuffle(pilot)
    for repo in MCQ_REPOS:
        chunks = {c["id"]: c["content"] for c in read_zip(repo) if c["path"].endswith(".py")}
        for row in main:
            if row["task"] == "mcq" and row["repo"] == repo:
                evidence = questions[int(row["id"].split("-")[1])]["chunks"]
                if not evidence or any(chunks.get(c["id"]) != c["content"] for c in evidence):
                    raise ValueError(f"Evidence missing from {repo} for {row['id']}")
    for split in counts:
        write_rows(OUT / f"{split}.jsonl", [r for r in rows if r["split"] == split])
    write_rows(OUT / "benchmark_1500.jsonl", main)
    write_rows(OUT / "pilot.jsonl", pilot)
    write_rows(OUT / "labels.jsonl", labels)
    manifest = dict(seed=SEED, counts=counts, tasks=Counter(r["task"] for r in main),
                    dev_test_jaccard_at_least_08=near_duplicates(main),
                    corpus_files={r: corpus(r) for r in MCQ_REPOS},
                    sources={k: dict(url=v, sha256=sha256((RAW / k).read_bytes()).hexdigest())
                             for k, v in URLS.items()},
                    outputs={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.jsonl"))})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(counts, manifest["tasks"], manifest["corpus_files"])


if __name__ == "__main__":
    build()
