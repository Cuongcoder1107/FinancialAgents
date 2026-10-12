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
Expansion, cùng retrieval result của chính entity đó. Graph xử lý operands tuần tự
theo thứ tự trong formula plan:

1. Với mỗi operand có evidence, gọi LLM riêng đúng một lần để trích xuất một giá
   trị JSON số, token số nguyên văn, evidence ID và trích dẫn nguyên văn.
2. Operand không có evidence được đánh dấu thiếu mà không gọi LLM. Các operand còn
   lại vẫn được xử lý để trả đầy đủ danh sách thiếu.
3. Kiểm tra citation thuộc đúng evidence group, quote và token số xuất hiện nguyên
   văn trong evidence, giá trị số khớp token đó, và formula operands khớp chính xác
   tham số của calculator allowlist.
4. Chỉ khi mọi operand có giá trị và citation hợp lệ, gọi calculator Python bằng
   `tool_name` từ formula plan.
5. Trả câu trả lời cụ thể, giá trị đầu vào và citations; nếu thiếu hoặc mơ hồ thì
   không tính kết quả.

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
