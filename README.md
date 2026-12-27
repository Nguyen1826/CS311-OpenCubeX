# OpenCubeX · CS311

OpenCubeX hỗ trợ developer đọc hiểu và sửa lỗi trong dự án Python. Khi trả lời câu hỏi về code, agent dẫn nguồn theo file và dòng. Giao diện gom các đoạn tham chiếu trùng nhau và cho phép mở đúng vị trí trong code.

![Giao diện OpenCubeX](docs/images/web-demo/workspace.png)

## Chạy trên máy cá nhân

Cần Python 3.11 trở lên, uv, Node.js và npm. Mở hai terminal tại thư mục gốc của repo.

### Backend

```powershell
Set-Location backend
uv sync --frozen
$env:LLM_PROVIDER = "fake"
uv run issue-agent-server --host 127.0.0.1 --port 8000
```

Chế độ fake dùng cho kiểm thử offline. Để dùng model thật, xem [cấu hình backend](backend/.env.example) và thiết lập biến môi trường cục bộ.

### Frontend

```powershell
Set-Location frontend
npm ci
npm run dev
```

Mở URL mà Vite hiển thị. Frontend chuyển các yêu cầu API đến cổng 8000 theo mặc định.

## Kiểm thử

- Trong frontend, chạy `node --test tests/citations.test.mjs` để kiểm tra trích dẫn và `npm run build` để tạo bản phát hành.
- Trong backend, đặt `LLM_PROVIDER=fake` rồi chạy `uv run pytest`.
- [Benchmark](backend/benchmarks/README.md) gồm SWE-QA, Multi-hop SWE-QA và SWE-bench Lite. Dữ liệu, model và kết quả chạy cục bộ không đi kèm mã nguồn.

## Nguồn gốc

Bản CS311 kế thừa [Coding Agent của nhóm 20](https://github.com/k19tvan/coding-agent/tree/40b9896e273b8ce1a7e5cf35ec10c97b3aaee141), bổ sung thay đổi về truy hồi code, kiểm tra bằng chứng, benchmark và giao diện citation. Các mốc Git lịch sử trong tài liệu benchmark thuộc repo gốc.
