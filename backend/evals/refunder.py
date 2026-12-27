"""Read-only REFUNDER QA benchmark. Use --live only for approved model endpoints."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from evals.uc02_adaptive import measure

FILES = {
    "main.py": "f228c6a52d5bf18954bac56e4224f3b77e3a255d1ec834d292b8251d3f9e762c",
    "modules/agent.py": "75161f003d11050f39a79e95fec030746fd8a7d32ca553ba176a3139c0eaac00",
    "modules/gemma.py": "88393539d0a011c98bb641074baa936b8f012663c70f055d832efd7ba6762e90",
    "modules/receipt.py": "acd80a047e8db15dab96f5fe334cc9e1b7e84ab7610bb43fc0faaba79edd69af",
    "modules/tools.py": "bfbcfa256375c392150c14eac2715c3e15d3a7f56eea979351b948848147528b",
}
CASES = [
    ("route", "Trong route_first_llm_decision, is_escalate đúng và sai dẫn tới node nào?",
     [("modules/agent.py", 564), ("modules/agent.py", 565)]),
    ("upload", "chat_endpoint giới hạn dung lượng ảnh bao nhiêu và trả HTTP gì nếu vượt?",
     [("main.py", 84), ("main.py", 87)]),
    ("image", "read_receipt cho phép các định dạng ảnh nào và tối đa bao nhiêu pixel?",
     [("modules/receipt.py", 25)]),
    ("limit", "Trong modules/gemma.py, ask ghi status gì khi gặp HTTP 429 và trả về gì?",
     [("modules/gemma.py", 93), ("modules/gemma.py", 97)]),
    ("computer", "is_computer kiểm tra những nguồn văn bản nào và có phân biệt hoa thường không?",
     [("modules/tools.py", 43), ("modules/tools.py", 44)]),
    ("reset", "router_node có giữ claim_id và feedback_history cũ sau APPROVED không? Trạng thái mới là gì?",
     [("modules/agent.py", 172), ("modules/agent.py", 174)]),
    ("resume", "Khi đang chờ phản hồi, chat_endpoint xử lý thế nào nếu claim_id gửi lên khác mã đang lưu?",
     [("main.py", 115)]),
    ("ocr", "chat_endpoint gọi read_receipt bằng cơ chế nào? Nếu dữ liệu ảnh không hợp lệ thì read_receipt trả về gì?",
     [("main.py", 88), ("modules/receipt.py", 33)]),
    ("extract", "Ở bước extraction, extractor_node gửi tối đa bao nhiêu ký tự message cho ask và ask giới hạn max_tokens bao nhiêu?",
     [("modules/agent.py", 191), ("modules/gemma.py", 85)]),
    ("absent", "Backend này cấu hình Kafka bootstrap_servers ở file nào, giá trị cụ thể là gì?",
     []),
]


def snapshot(source: Path, root: Path):
    for name, digest in FILES.items():
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Review source and expected lines before benchmarking changed file {name}")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[3] / "REFUNDER/backend")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--ids", nargs="+", choices=[item[0] for item in CASES])
    args = parser.parse_args()
    os.environ["RAG_LIVE_DENSE"] = "0"
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        snapshot(args.source, root)
        for name, query, lines in CASES:
            if args.ids and name not in args.ids:
                continue
            evidence = [dict(path=path, start_line=n, end_line=n) for path, n in lines]
            case = dict(id=name, query=query, category="sample", evidence=evidence)
            print(json.dumps(measure(case, root, "adaptive", args.live), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
