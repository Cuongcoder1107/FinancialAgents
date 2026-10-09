# Agent Reviewer hiện tại

## Vai trò

Reviewer kiểm tra độc lập answer/calculation trước khi finalize. Agent nhận question, answer/calculation, evidence và tool trace do caller cung cấp. Agent không đọc MySQL, không ghi DB và không gọi agent khác.

## File chính

- `Test/agents/reviewer/agent.py`
- `Test/skills/reviewer_prompt.py`
- `Test/agents/reviewer/__init__.py`

## API hiện có

```python
review_financial_answer(
    question: str,
    answer: dict,
    evidence: list[dict],
    *,
    tool_trace: dict | None = None,
    prior_findings: list[dict] | None = None,
) -> dict
```

Nếu không có evidence, agent trả review `blocked` base mà không gọi LLM.

## Output contract

```json
{
  "verdict": "accept | revise | blocked",
  "findings": [
    {
      "category": "missing_evidence | wrong_scope | conflicting_source | wrong_formula | wrong_tool | wrong_argument | unit_mismatch | arithmetic_mismatch | unsupported_claim",
      "severity": "blocking | warning",
      "description": "...",
      "evidence_ids": ["ev-..."],
      "action": "query_more | rerun_solving | clarify_user | accept"
    }
  ],
  "approved_result_ids": ["calc-..."],
  "summary": "..."
}
```

## Validation hiện có

- Kiểm tra keys thiếu/thừa.
- Kiểm tra enum verdict/category/severity/action.
- Finding không được reference evidence id ngoài danh sách caller cung cấp.
- `accept` không được có blocking finding.
- `revise`/`blocked` phải có ít nhất một blocking finding.
- `accept` findings nếu có phải dùng `action=accept`.

## Tương tác orchestrator

Orchestrator gọi Reviewer sau Retrieval hoặc Solving, lưu output qua `save_review()` và route:

- `accept` -> finalize.
- `blocked` -> finalize.
- `query_more` -> Expansion/Retrieval nếu còn budget.
- `rerun_solving` -> Solving nếu còn budget.

## Giới hạn hiện tại

- Reviewer base chủ yếu dựa vào LLM, chưa có checker code độc lập cho arithmetic/tool arguments.
- Chưa có read tools nâng cao để Reviewer tự yêu cầu thêm evidence trong cùng session.
- Chưa có feedback memory promotion workflow.

