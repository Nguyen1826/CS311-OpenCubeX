# Coding Agent Benchmark 1500

[Báo cáo pilot 60 câu](pilot_report.md) · [Baseline](../../baseline.md) · [Kế hoạch cải tiến](../../implemetationplan.md)

Tập đánh giá nội bộ cho Coding Agent tại B0 `40b9896e273b8ce1a7e5cf35ec10c97b3aaee141`. Điểm của từng nhóm có ý nghĩa khác nhau nên báo cáo riêng. Chỉ phần pilot được chạy trực tiếp với Gemma trong đợt chuẩn bị này.

| Nguồn | Dev | Test | Đơn vị chấm |
|---|---:|---:|---|
| [SWE-QA Benchmark](https://huggingface.co/datasets/swe-qa/SWE-QA-Benchmark) | 240 | 480 | Câu trả lời mở, 48 câu trên mỗi repo |
| [Multi-hop SWE-QA](https://github.com/lailanelkoussy/swe-qa) | 160 | 320 | Câu trắc nghiệm, 20 câu mỗi loại trên mỗi repo |
| [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) | 0 | 300 | Issue giải quyết được theo harness chính thức |
| Tổng | 400 | 1.100 | 1.500 |

Tập dev chính thức của Lite gồm 23 case riêng trong `lite_dev.jsonl`. Không cộng 23 case hay 60 câu pilot vào tổng 1.500. Các file tải, corpus, đáp án và kết quả lưu riêng tại máy. Không đưa chúng vào Git hoặc index repo khi đánh giá chính Coding Agent. Xem điều kiện của từng nguồn trước khi phân phối. Tác giả Multi-hop SWE-QA ghi mục đích nghiên cứu.

## Tạo dữ liệu

Chạy từ `backend/`. Chỉ bước chuẩn bị cần PyArrow. Python dùng cho bước này cần có PyArrow hoặc dùng `uv run --frozen --with pyarrow python -m benchmarks.prepare`.

```powershell
uv sync --frozen
python -m benchmarks.download
python -m benchmarks.prepare
python -m benchmarks.fetch_qa
```

- `fetch_qa` tải 15 checkout nông theo commit của tác giả vào `repos/qa/`. Lệnh kiểm tra phiên bản và trạng thái Git, dừng nếu có thay đổi cục bộ. Hai file thử nghiệm encoding của Sphinx giữ nguyên byte gốc qua thuộc tính Git riêng trong bản tải.
- [Manifest](datasets/processed/manifest.json) lưu SHA-256 dữ liệu gốc, URL cố định theo revision, seed 20261224, thống kê và checksum từng đầu ra. Dùng Python 3.13 để tái lập cách trộn.
- [Bộ 1.500 mẫu](datasets/processed/benchmark_1500.jsonl) chứa ID, loại nhiệm vụ, repo, câu hỏi, split và trường riêng như options hoặc commit. Chỉ ghép [nhãn](datasets/processed/labels.jsonl) theo ID trong bước chấm. File nhãn chứa cả 23 case Lite dev.
- [Dev](datasets/processed/dev.jsonl) dùng Flask, Requests, pytest, pylint và Conan cho QA. MCQ dùng 4 repo đầu. Các repo còn lại dành cho [test](datasets/processed/test.jsonl). Lite giữ nguyên split gốc nên có thể dùng cùng repo với QA dev. Không dùng kết quả Lite test để tối ưu.
- MCQ lấy mẫu không hoàn lại từ 9.072 câu theo repo và loại suy luận. Loại lựa chọn lặp, câu trùng sau chuẩn hóa chữ hoa và khoảng trắng, bằng chứng ngoài Python. Xác minh nội dung từng chunk tham chiếu trong corpus công khai. Một câu cần `tox.ini` đã được thay bằng câu cùng nhóm.
- [Pilot](datasets/processed/pilot.jsonl) lấy 15 câu mỗi loại trên Flask và Requests. Các file Python được ghép theo `path` và `order_in_file` từ toàn bộ chunk của repo, không dùng code gợi ý riêng từng câu. Chỉ dùng để đọc. Dòng và nội dung ghép có thể khác checkout gốc, không chạy code trong corpus.

## Đo Gemma và chấm điểm

Chỉ chạy live khi được phép gửi nội dung công khai tương ứng đến endpoint đã cấu hình. Lệnh đầu dùng lại kết quả theo ID, có thể tốn nhiều token khi bộ đọc mở rộng sang toàn bộ repo. Giữ riêng thư mục kết quả của mỗi phiên bản trước khi chạy phiên bản mới.

Runner chặn chuyển hướng HTTP trong tiến trình benchmark. Khi truy vấn dừng vì lỗi provider, runner ghi riêng vào `*.errors.jsonl` và dừng đợt. Lần chạy tiếp theo thử lại ID chưa có kết quả. Giữ các lần thất bại trong báo cáo độ ổn định và thời gian thực tế. Không dùng bộ chấm trên file lỗi. Cơ chế này chỉ áp dụng cho lệnh benchmark, không thay đổi backend web.

```powershell
uv run --frozen --env-file .env python -m benchmarks.run_benchmark --live --limit 60
uv run --frozen python -m benchmarks.evaluate
```

- **MCQ** dùng `query_codebase` với câu hỏi và bốn lựa chọn. Bộ chấm nhận một nhãn A–D rõ ràng. Câu lỗi, từ chối, thiếu lựa chọn, nhiều nhãn mâu thuẫn đều tính sai. Không tự đoán từ nội dung. Kiểm tra các trường hợp không nhận được lựa chọn trong JSONL.
- [CSV](results/pilot.csv) lưu điểm từng lượt. [Tổng hợp](results/pilot.summary.json) tách theo repo, loại câu và cách đọc. P50 là trung vị, P95 dùng thứ hạng làm tròn lên. Thời gian bao gồm gọi agent đến khi nhận kết quả, không gồm khởi động web hay router. Chỉ cộng token có đủ usage và báo số lượt có dữ liệu. `cited_file_recall` đo phần file bằng chứng xuất hiện trong trích dẫn đầu ra. Đây là thước đo cấp file, không xác nhận tính đúng của phát biểu hoặc thứ hạng retrieval.
- **QA mở** cần checkout sạch ở `benchmarks/repos/qa/<repo>` theo [bảng commit tác giả](https://github.com/peng-weihan/SWE-QA-Bench/blob/c13deac7a0d99b0ca2e593e004c4739475785b08/repo_commit.txt). Ví dụ thêm `--split dev --task qa --repo flask --limit 1` vào lệnh live. Chạy evaluator với `--predictions benchmarks/results/dev-qa-flask.jsonl` để xuất phiếu chấm. Người chấm đọc source đúng commit và đáp án, đánh dấu đúng, đủ và có bằng chứng theo thang 0/1. Chạy lại để tổng hợp sau khi điền đủ. Không dùng bản ghép chunk của MCQ thay checkout QA.
- **Sửa lỗi** cần sinh patch trên đúng `base_commit`, đưa dự đoán cho [SWE-bench harness](https://github.com/SWE-bench/SWE-bench) trong môi trường Docker tách biệt. Không cung cấp patch chuẩn hoặc test ẩn cho agent. `python -m benchmarks.evaluate --repair-report <report.json>` đọc `resolved_ids` từ báo cáo chính thức và chia cho đủ 300 case test. Runner QA không tự sinh hay thực thi patch.
- **Giới hạn** của pilot là mẫu nhỏ, chỉ hai repo và một lần mỗi câu. Tập này không chấm chất lượng tiếng Việt, phân luồng, hội thoại dài hoặc phê duyệt. B0 chính thức cần chốt lại chi phí, đo trên tập giữ riêng và tránh chạy test khác cùng lúc.
