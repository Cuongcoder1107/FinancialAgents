# Agent Solving hiện tại

## Vai trò

Solving xử lý một yêu cầu tính toán tài chính dựa trên evidence do caller cung cấp. Agent không truy MySQL/Neo4j, không gọi Expansion/Retrieval, không persist.

## File chính

- `Test/agents/solving/agent.py`
- `Test/skills/solving_prompt.py`
- `Test/tools/calculator.py`

## API hiện có

```python
solve_financial_question(
    question: str,
    evidence: list[dict],
) -> dict
```

Evidence yêu cầu `evidence_id` và `raw_text` hoặc `text`. Metadata nguồn/trang là optional nhưng được giữ trong citations public.

## Quy trình hiện tại

1. Validate question và evidence.
2. Gửi question, evidence và calculator tool specs cho LLM.
3. LLM trả JSON plan.
4. Validate status/tool/arguments/citations.
5. Citation quote phải tồn tại trong evidence và chứa số được dùng.
6. Nếu `needs_data`, trả missing fields và không gọi calculator.
7. Nếu `ready`, gọi calculator local bằng `.invoke()`.
8. Trả output có status/result/unit/citations.

## Status output

- `calculated`
- `needs_data`
- `unsupported`
- `error`

## Calculator tools hiện có

Calculator logic nằm ở `Test/tools/calculator.py`.

Có các tool ratio cơ bản: current ratio, quick ratio, cash ratio, debt ratios, interest coverage, inventory turnover, DSO, receivables turnover, total asset turnover, gross margin, net margin, ROA, ROE.

## LangGraph calculator tools

Các calculator tools xác định cho Solving LangGraph được đặt tại
`Test/langgraph_agents/solving/calculators.py`; mỗi công thức trong
`Test/data/financial_formulas.md` có một `@tool` riêng. `CALCULATION_TOOLS`
liệt kê các tool và `get_calculation_tool(tool_name)` tra cứu tool theo
`tool_name` trong formula plan. Formula registry của Expansion cung cấp plan
đồng bộ cho đủ 14 công thức.

- Các chỉ số có bình quân nhận số đầu kỳ và cuối kỳ, rồi tự tính trung bình số học.
- Phần trăm được trả về theo thang 0-100; tỷ số `lần` và DSO theo `ngày`.
- Tool từ chối input không hữu hạn và mẫu số bằng 0 thay vì trả kết quả giả.
- Các tool trả giá trị số chưa làm tròn; việc định dạng câu trả lời thuộc Solving.

## Tương tác storage/orchestrator

Orchestrator đọc evidence từ `ArtifactRepository.get_evidence_by_ids()`, gọi Solving, sau đó lưu output qua `save_calculation()` và `calculation_evidence`.

## Giới hạn hiện tại

- Chưa có repair prompt riêng khi Reviewer chỉ ra wrong formula/argument.
- `unsupported` hiện được repository map sang calculation status `error` khi lưu.
- Chưa có formula versioning chi tiết ngoài tham số optional trong repository.

## LangGraph Solving agent

Solving xử lý một entity mỗi lần. Đầu vào gồm câu hỏi, entity và formula plan từ
Expansion, cùng retrieval result của chính entity đó. Graph chạy các bước:

1. Kiểm tra formula plan, calculator, phạm vi entity và Retrieval; khởi tạo state
   tạm để tích lũy các giá trị trích xuất.
2. Với từng operand theo thứ tự formula plan, tìm đúng evidence group. Nếu có
   evidence, gọi LLM riêng chỉ với định nghĩa operand, phạm vi báo cáo và danh
   sách evidence của operand đó; không gửi calculator spec ở bước trích xuất.
   LLM trả chuỗi số giữ nguyên độ lớn nguồn, `table_unit`, evidence ID và lý do.
   Ví dụ ROE cần tổng dòng “Vốn chủ sở hữu” (thường mã 410), không dùng “Vốn góp
   của chủ sở hữu” (thường mã 411) hoặc cấu phần riêng lẻ. Operand không có
   evidence được ghi nhận thiếu; các operand còn lại vẫn được xử lý.
3. Kiểm tra schema, định dạng số, evidence ID thuộc đúng group, và đơn vị phản hồi
   khớp chunk nguồn. Nếu operand thiếu/mơ hồ, graph dừng trước bước chuẩn hóa và
   trả lỗi trạng thái, không gọi calculator.
4. Chỉ khi đã có đủ operands, gọi LLM chuẩn hóa một lần. Lần gọi này nhận toàn bộ
   giá trị đã trích cùng evidence ID/đơn vị nguồn, công thức và mô tả/schema chi
   tiết của calculator. LLM chỉ được đề xuất chuyển scale (ví dụ `Triệu VND` sang
   `VND` cơ sở), không được thay đổi hay trích lại giá trị.
5. Python xác minh kết quả chuẩn hóa khớp chính xác với chuyển đổi scale được hỗ
   trợ, kiểm tra các tham số và currency; không tự quy đổi VND sang USD nếu thiếu
   tỷ giá. Nếu table unit không được hỗ trợ, trả `ambiguous` tại bước chuẩn hóa;
   không dừng như lỗi trích xuất và không gọi calculator. Sau đó mới gọi
   calculator Python.
6. Trả kết quả, inputs đã dùng và citations. Nếu dữ liệu thiếu hoặc mơ hồ thì không
   tính kết quả.

Graph state chỉ giữ dữ liệu tạm trong invocation; không cần MySQL hay checkpointer
cho luồng này.

### Structured agent logs

Các graph Expansion, Retrieval, Solving và hai pipeline tích hợp ghi log có cấu
trúc vào `Test/log.json`, thay vì ghi chi tiết từng bước ra terminal. Mỗi lần chạy
graph độc lập sẽ ghi đè file; khi graph agent được gọi bên trong một pipeline, các
event được gom vào cùng một lần chạy pipeline. JSON phiên bản 2 gồm `run_id`,
entrypoint, thời điểm, trạng thái và danh sách event có `agent`, timestamp,
`step`, `phase`, `details`.
Mỗi event chỉ ghi `input` hoặc `output` của các bước xử lý chính; log không ghi
prompt/raw response nội bộ của LLM, các lần gọi tool riêng lẻ, hay embedding
vectors. Expansion ghi các bước extract, resolve, plan và finalize. Retrieval ghi
build task, retrieve task, collect và broaden. Solving ghi validation, trích
operand, chuẩn hóa, calculator và finalize. File được ghi atomically; pipeline
không chạy bước nào thì không ghi đè log gần nhất. Khi invocation thất bại, loại
lỗi và thông báo được lưu ở trường gốc `error`.

Log có thể chứa câu hỏi và nội dung/evidence từ báo cáo tài chính; cần bảo vệ file
theo chính sách dữ liệu của môi trường chạy.

Graph được expose qua `build_solving_graph()` và `solve_entity()` trong
`langgraph_agents/solving/graph.py`. API độc lập nhận một entity tại
`POST /agents/solving`; body gồm `question`, `entity_index`, `entity`,
`entity_plan` và `retrieval_result`. Có thể bật `include_trace` để xem lần lượt
các node xử lý operand.

## Full Expansion-Retrieval-Solving pipeline

`build_expansion_retrieval_solving_graph()` trong
`langgraph_agents/integration/expansion_retrieval_solving.py` chạy Expansion,
Retrieval và Solving lần lượt cho từng entity. Search entity chỉ chạy Retrieval;
calculate entity chạy tiếp Solving sau Retrieval. Kết quả giữ danh sách
`retrievals`, `solvings`, các câu trả lời `answers` và chuỗi tổng hợp `answer`.
API đầy đủ là `POST /pipelines/expansion-retrieval-solving` với body chỉ cần
`question` và tùy chọn `include_trace`.
