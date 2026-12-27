"""Prepare pinned, read-only QA targets without installing or executing their code."""
from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
from urllib.request import Request, urlopen

from .download import RAW, REPOS, ROOT


def resolve_revision(url, short):
    match = re.fullmatch(r"https://github.com/([\w.-]+/[\w.-]+)", url)
    if not match or not re.fullmatch("[a-f0-9]{7,40}", short):
        raise ValueError("Invalid GitHub target")
    request = Request(f"https://api.github.com/repos/{match[1]}/commits/{short}",
                      headers={"Accept": "application/vnd.github.sha"})
    with urlopen(request, timeout=30) as response:
        sha = response.read(64).decode().strip()
    if not re.fullmatch("[a-f0-9]{40}", sha) or not sha.startswith(short):
        raise ValueError(f"Revision mismatch for {url}")
    return sha


def fetch_target(line):
    url, short = line.split()
    name = url.rsplit("/", 1)[1]
    if name not in REPOS:
        raise ValueError(name)
    directory = ROOT / "repos/qa" / name

    def git(*args):
        return subprocess.check_output(["git", "-C", str(directory), "-c", "core.autocrlf=false",
                                        "-c", "core.longpaths=true", *args], text=True).strip()

    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Unexpected target directory")
    if not any(directory.iterdir()):
        git("init", "--quiet")
    if not (directory / ".git").is_dir():
        raise ValueError(f"Existing non-repository at {directory}")
    # These two fixtures deliberately contain invalid UTF-8. Keep their blob bytes.
    attributes = directory / ".git/info/attributes"
    if name == "sphinx" and not attributes.exists():
        attributes.write_text(
            "tests/roots/test-root/wrongenc.inc -working-tree-encoding -text\n"
            "tests/roots/test-warnings/wrongenc.inc -working-tree-encoding -text\n",
            encoding="ascii",
        )
    if not git("rev-list", "--all", "--max-count=1"):
        sha = resolve_revision(url, short)
        git("fetch", "--quiet", "--no-tags", "--depth=1", url, sha)
        git("checkout", "--quiet", "--detach", sha)
    head = git("rev-parse", "HEAD")
    if not head.startswith(short) or git("status", "--porcelain", "--ignored"):
        raise ValueError(f"Expected clean checkout of {name} at {short}")
    print(name, head, flush=True)


if __name__ == "__main__":
    lines = (RAW / "repo_commit.txt").read_text(encoding="utf8").splitlines()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch_target, filter(None, lines)))
