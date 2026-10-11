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
2. Gửi question, evidence, calculator tool specs và calculator metadata cho LLM.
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

Metadata về metric, alias, công thức, operands và result unit cũng nằm trong `Test/tools/calculator.py` tại `CALCULATOR_TOOL_METADATA`. Solving dùng metadata này để mô tả tool cho LLM và xác định `result_unit`; Expansion dùng cùng metadata thông qua `Test/tools/formula_plan_registry.py`.

## Tương tác storage/orchestrator

Orchestrator đọc evidence từ `ArtifactRepository.get_evidence_by_ids()`, gọi Solving, sau đó lưu output qua `save_calculation()` và `calculation_evidence`.

## Giới hạn hiện tại

- Chưa có repair prompt riêng khi Reviewer chỉ ra wrong formula/argument.
- `unsupported` hiện được repository map sang calculation status `error` khi lưu.
- Chưa có formula versioning chi tiết ngoài tham số optional trong repository.
- Solving hiện vẫn tự validate JSON plan rồi gọi `.invoke()` thủ công; chưa chuyển hẳn sang `llm.bind_tools()` + LangGraph `ToolNode`.


