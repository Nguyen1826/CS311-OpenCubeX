# Kết quả pilot Gemma ngày 24/12/2026

**Gemma 4 26B trả lời đúng 31/60 câu (51,67%)** trên 60 câu Multi-hop SWE-QA lấy từ tập phát triển. Đây là điểm thử nghiệm cho RAG trực tiếp trên hai corpus Python tái dựng. Chưa đánh giá 1.100 mẫu test giữ riêng hay luồng chat qua router.

## Điều kiện đo

- Backend `40b9896e273b8ce1a7e5cf35ec10c97b3aaee141`, không đổi `backend/src`. Chạy `query_codebase` trên Windows với `gemma-4-26b`, `openai_compatible`, `RAG_STRATEGY=adaptive`, top_k mặc định 5. Câu đầu kiểm tra kết nối và 59 câu sau ở tiến trình kế tiếp. Các lượt trong mỗi tiến trình chạy tuần tự, có tái sử dụng index. Có chạy pytest song song trong một phần thời gian, nên cần đo lại latency trên máy rảnh.
- Chọn 30 câu Flask và 30 câu Requests, mỗi repo có 15 câu về khai báo và gọi, 15 câu về tương tác. Mỗi câu đo một lần. Đưa câu hỏi và bốn lựa chọn vào agent, yêu cầu chọn nhãn kèm trích dẫn. Đáp án và danh sách bằng chứng để riêng.
- Corpus gồm 80 file Flask và 35 file Requests ghép từ các chunk Python công khai. Đã đối chiếu nội dung tất cả chunk chuẩn của 60 câu trước khi chấm. Dòng của corpus có thể khác checkout gốc. Điều kiện tự truy hồi khác với việc cung cấp sẵn code theo câu hỏi trong thiết lập Oracle của tác giả.
- [Manifest và checksum](datasets/processed/manifest.json) · [Dữ liệu đầu vào](datasets/processed/pilot.jsonl) · [Dự đoán](results/pilot.jsonl) · [CSV từng lượt](results/pilot.csv) · [Kết quả theo nhóm](results/pilot.summary.json)

## Chất lượng

| Nhóm | Đúng | Không có nhãn A–D | Thời gian trung bình |
|---|---:|---:|---:|
| Flask | 14/30 | 9 | 18,997 giây |
| Requests | 17/30 | 7 | 13,281 giây |
| Khai báo và gọi | 20/30 | 5 | 14,757 giây |
| Tương tác giữa các thành phần | 11/30 | 11 | 17,520 giây |

Hai cặp hàng là hai cách phân nhóm cùng 60 câu. Có 44 câu chọn được phương án, gồm 31 đúng và 13 sai. Trong 16 câu còn lại, 11 câu trả về thiếu bằng chứng hoặc `NO_EVIDENCE`, 5 lượt mang trạng thái failed. Cả 5 trace lỗi ghi `rag_llm_error` với `ValueError`. Cần kiểm tra thêm trước khi kết luận nguyên nhân.

Tỷ lệ bao phủ file chuẩn bằng trích dẫn cuối câu trả lời trung bình **46,67%**. Chỉ số này không đo thứ hạng retrieval, cũng không chứng minh trích dẫn hỗ trợ đúng từng phát biểu.

## Tốc độ và tài nguyên

| Kết quả đọc | Lượt | Đúng | Lần gọi LLM | Tổng token | Thời gian TB |
|---|---:|---:|---:|---:|---:|
| Dừng ở đoạn đã chọn | 11 | 5 | 18 | 84.853 | 5,219 giây |
| Hoàn tất qua đọc toàn repo | 44 | 26 | 601 | 7.071.183 | 18,132 giây |
| Lỗi, không có nhãn kết quả retrieval | 5 | 0 | 75 | 947.224 | 22,620 giây |
| **Tổng** | **60** | **31** | **694** | **8.103.260** | **16,139 giây** |

- P50 là 14,383 giây, P95 là 31,745 giây. Tổng thời gian các lượt là 968,325 giây.
- Ghi nhận đủ usage cho 60/60 lượt, gồm 8.069.225 token vào và 34.035 token ra. Trung bình 135.054 token/câu. Chưa có đơn giá xác minh nên không quy đổi ra tiền.
- 44 lượt hoàn tất qua đọc toàn repo chiếm 87,26% token. Đây là nhóm agent tự chọn theo câu hỏi, không thể suy ra quan hệ nhân quả hoặc mức tiết kiệm khi tắt full scan.

## Thử nghiệm tiếp theo

1. Kiểm tra 5 lượt lỗi và thêm test tái hiện từ dữ liệu giả lập. Xem các bước trước `ValueError`, không tự quy cho endpoint.
2. Với 11 câu thiếu bằng chứng, đối chiếu đoạn đã chọn, phần bị cắt và trích dẫn với danh sách file chuẩn sau mỗi lần chạy. Kiểm tra riêng câu cần nhiều file.
3. So sánh B0 với mở rộng theo dependency trước khi full scan trên cùng 60 ID. Theo dõi accuracy, bỏ sót bằng chứng, P95 và tổng token. Chốt ngân sách trước khi chạy trên repo lớn. Giữ tập test độc lập cho đánh giá cuối.
