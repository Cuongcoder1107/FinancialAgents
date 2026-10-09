# Agent Expansion Hiện Tại

## Vai Trò

Expansion agent biến câu hỏi người dùng thành output có cấu trúc để các bước sau xử lý. Agent không truy chunk báo cáo, không tính toán kết quả cuối và không tự mở database.

Luồng hiện tại:

```text
question
-> entity extraction skill
-> company lookup tool nếu cần
-> entity planning skill cho từng entity
-> formula plan registry tool nếu intent=calculate
-> expansion output
```

## File Chính

- `Test/agents/expansion/agent.py`
- `Test/agents/expansion/schema.py`
- `Test/skills/expansion_entity_extraction_prompt.py`
- `Test/skills/expansion_entity_planning_prompt.py`
- `Test/skills/company_resolution_prompt.py`
- `Test/tools/company_lookup.py`
- `Test/tools/formula_plan_registry.py`

## API Python

```python
expand_query(
    question: str,
    *,
    company_by_code=None,
    company_candidates=None,
) -> dict
```

`company_by_code` và `company_candidates` là dependency injection để test hoặc thay provider. Nếu không truyền, Expansion dùng company lookup tool mặc định.

## Bước 1: Entity Extraction

Skill này chỉ trích xuất entity atomic:

```text
1 công ty + 1 năm + 1 kỳ báo cáo + 1 loại báo cáo
```

Output nội bộ:

```json
{
  "entities": [
    {
      "company_code": "AAA",
      "company_name": null,
      "report_year": 2024,
      "reporting_period": "cả năm",
      "report_type": "hợp nhất"
    }
  ],
  "direct_response": null
}
```

## Bước 2: Company Lookup

Expansion có thể enrich công ty bằng:

- `search_company_by_stock_symbol()`
- `search_company_candidates()`

Ví dụ:

```json
{
  "company_code": "AAA",
  "company_name": "Công ty Cổ phần Nhựa An Phát Xanh"
}
```

## Bước 3: Entity Planning

Skill này chạy riêng cho từng entity. Nó chọn:

- `intent`: `search` hoặc `calculate`;
- `metric_key`: ví dụ `roe`, `roa`, `cash_ratio`;
- `search_focus`;
- `keywords`;
- `reason`.

Ví dụ output nội bộ:

```json
{
  "intent": "calculate",
  "metric_key": "roe",
  "search_focus": "ROE của AAA năm 2024",
  "keywords": ["ROE"],
  "reason": "Người dùng yêu cầu tính ROE."
}
```

Skill này không tự viết công thức. Nếu cần tính toán, công thức được lấy từ registry.

## Bước 4: Formula Plan Registry

Nếu entity planning trả `intent=calculate`, Expansion gọi:

```python
get_formula_plan("roe")
```

Tool trả formula plan chuẩn:

```json
{
  "metric": "roe",
  "display_name": "ROE",
  "tool_name": "calculate_roe",
  "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
  "result_unit": "%",
  "operands": [
    {
      "name": "net_income",
      "description": "lợi nhuận sau thuế",
      "search_terms": ["lợi nhuận sau thuế", "lãi sau thuế"],
      "required": true
    }
  ]
}
```

## Output Contract

Expansion trả format backward-compatible và thêm `entity_plans`:

```json
{
  "intent": "calculate",
  "entities": [
    {
      "company_code": "AAA",
      "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
      "report_year": 2024,
      "reporting_period": "cả năm",
      "report_type": "hợp nhất",
      "key": {
        "semantic_query": "ROE của AAA năm 2024",
        "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu"]
      },
      "need_calculate": true
    }
  ],
  "direct_response": null,
  "entity_plans": [
    {
      "entity_index": 0,
      "intent": "calculate",
      "metric_key": "roe",
      "formula_plan": {},
      "retrieval_plan": {},
      "reason": "Người dùng yêu cầu tính ROE."
    }
  ]
}
```

## Tương Tác Với Retrieval

Retrieval hiện hỗ trợ 2 đường:

```text
retrieve(expansion_output)
retrieve_entity_plan(question, entity_index, entity, entity_plan)
```

Đường cũ `retrieve(expansion_output)` vẫn đọc:

```text
intent
entities[].key.semantic_query
entities[].key.keywords
entities[].need_calculate
```

Đường mới dùng:

```text
entity_plans[].formula_plan
entity_plans[].retrieval_plan
```

Với `intent=calculate`, Retrieval tạo task theo từng operand trong `formula_plan.operands`.

## Lưu Database

Bản thân agent không ghi database. Việc lưu được thực hiện bên ngoài agent:

- Full workflow: orchestrator lưu full output vào `agent_runs.output_json`.
- API riêng `/agents/expansion`: API wrapper tạo session/run rồi gọi `save_expansion_result()`.

`save_expansion_result()` chỉ ghi các row theo từng entity vào `expansion_outputs`:

- `output_type = entity`
- `output_type = plan`

Không còn ghi `output_type = final`. Full Expansion output nằm trong `agent_runs.output_json`.

Mỗi row `entity`/`plan` có:

```text
entity_index
status = pending | processing | completed | failed | skipped
```

## Giới Hạn Hiện Tại

- Orchestrator vẫn gọi `expand_query(question)` một lần cho toàn câu hỏi.
- Entity-by-entity workflow chưa được nối trong LangGraph.
- Retrieval đã dùng `entity_plans` ở mức agent/API, nhưng orchestrator full workflow vẫn đi qua wrapper tương thích cũ.
- Solving chưa nhận trực tiếp `formula_plan`/`evidence_groups` theo từng entity.
- Mixed intent theo từng entity đã có contract, nhưng route orchestrator hiện vẫn dựa vào top-level intent.
