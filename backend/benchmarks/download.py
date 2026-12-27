"""Download public data only. No model credentials required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets/raw"
QA = "f048f07da234b39e32937f115d027c5b71acd54e"
MCQ = "9fa0595ad52c0b2ae8ec4a52b042e2d13b1a142a"
LITE = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"
REPOS = "astropy conan django flask matplotlib pylint pytest reflex requests scikit-learn sphinx sqlfluff streamlink sympy xarray".split()
MCQ_REPOS = "astropy django flask marshmallow matplotlib pylint pytest requests scikit-learn seaborn sphinx xarray".split()
GITHUB = f"https://raw.githubusercontent.com/lailanelkoussy/swe-qa/{MCQ}/datasets"
URLS = {
    "repo_commit.txt": "https://raw.githubusercontent.com/peng-weihan/SWE-QA-Bench/c13deac7a0d99b0ca2e593e004c4739475785b08/repo_commit.txt",
    **{f"{repo}.zip": f"{GITHUB}/repos/{repo}.zip" for repo in MCQ_REPOS},
    "mcq.zip": f"{GITHUB}/mcq_dataset.zip",
    **{f"{split}.parquet": f"https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/{LITE}/data/{split}-00000-of-00001.parquet"
       for split in ("test", "dev")},
    **{f"{repo}.jsonl": f"https://huggingface.co/datasets/swe-qa/SWE-QA-Benchmark/resolve/{QA}/{repo}.jsonl" for repo in REPOS},
}


def fetch(name):
    RAW.mkdir(exist_ok=True, parents=True)
    dest = RAW / name
    if dest.exists():
        return
    for attempt in range(3):
        try:
            with urlopen(URLS[name], timeout=90) as response:
                data = response.read()
            if not data.startswith((b"{", b"PK", b"PAR1", b"https://github.com/")):
                raise ValueError("Unexpected response")
            dest.write_bytes(data)
            print(name, len(data), flush=True)
            return
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, URLS))
