# Agent Expansion Hiện Tại

## Vai Trò

Expansion Agent nhận câu hỏi người dùng và biến nó thành metadata có cấu trúc để Retrieval/Solving xử lý tiếp.

Agent hiện làm các việc chính:

- Trích xuất entity scope: công ty, năm, kỳ báo cáo, loại báo cáo.
- Resolve mã/tên công ty bằng tool company lookup.
- Lập kế hoạch cho từng entity: `search`, `calculate`, hoặc `other`.
- Nếu là `calculate`, chọn `metric_key` rồi lấy công thức chuẩn từ metadata của calculator tool thông qua formula registry adapter.
- Sinh `entities[].key` và `entity_plans[]` để Retrieval dùng tiếp.

Agent không truy xuất chunk báo cáo, không lấy evidence, không tính kết quả cuối cùng và không tự ghi database.

## File Chính

- `Test/agents/expansion/agent.py`
- `Test/agents/expansion/schema.py`
- `Test/skills/expansion_entity_extraction_prompt.py`
- `Test/skills/expansion_entity_planning_prompt.py`
- `Test/skills/company_resolution_prompt.py`
- `Test/skills/financial_chunk_policy.py`
- `Test/tools/calculator.py`
- `Test/tools/company_lookup.py`
- `Test/tools/formula_plan_registry.py`

## Public API

```python
expand_query(
    question: str,
    *,
    company_by_code=DEFAULT_COMPANY_TOOL,
    company_candidates=DEFAULT_COMPANY_TOOL,
) -> dict
```

Nếu không truyền `company_by_code` và `company_candidates`, Expansion dùng tool mặc định:

- `search_company_by_stock_symbol`
- `search_company_candidates`

Trong test có thể truyền callable hoặc `None` để override/tắt company lookup.

## Luồng Tổng Quát

```text
question
-> entity extraction LLM
-> validate extraction result
-> repair missing company nếu câu hỏi có ticker rõ ràng
-> enrich/resolve company
-> entity planning LLM cho từng entity
-> nếu calculate: get_formula_plan(metric_key)
-> tạo retrieval_plan
-> tạo entities đầy đủ
-> validate final output
-> return expansion output
```

## Bước 1: Entity Extraction

Expansion gọi LLM với prompt:

```python
ENTITY_EXTRACTION_SYSTEM_PROMPT
```

Hàm liên quan:

```python
_call_agent(question)
_validate_extraction_result(result, question=question)
```

Output mới mà bước này kỳ vọng:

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

Nếu câu hỏi không thuộc phạm vi xử lý báo cáo tài chính, LLM có thể trả:

```json
{
  "entities": [],
  "direct_response": "..."
}
```

Khi `direct_response` khác `null`, Expansion chuyển kết quả thành:

```json
{
  "intent": "other",
  "entities": [],
  "direct_response": "...",
  "entity_plans": []
}
```

## Bước 2: Validate Và Normalize Entity Scope

Entity extraction mới chỉ chứa scope:

```text
company_code
company_name
report_year
reporting_period
report_type
```

Validation nằm ở:

```python
_validate_scope_entity(entity, index)
```

Quy tắc chính:

- Mỗi entity phải có `company_code` hoặc `company_name`.
- `report_year` nếu có phải là số nguyên từ 1900 đến 2100.
- `reporting_period` được normalize bằng `normalize_reporting_period`.
- `report_type` được normalize bằng `normalize_report_type`.
- `reporting_period` phải thuộc `VALID_PERIODS` nếu không null.
- `report_type` phải thuộc `VALID_REPORT_TYPES` nếu không null.
- `company_code` được uppercase.

## Bước 3: Repair Missing Company

Nếu LLM tạo entity thiếu công ty nhưng câu hỏi có ticker rõ ràng, code cố gắng sửa bằng regex.

Hàm liên quan:

```python
_extract_company_mentions(question)
_repair_missing_company_entities(question, entities)
```

Ví dụ câu hỏi:

```text
So sánh doanh thu của AAA và ABB năm 2024
```

Nếu một entity bị thiếu `company_code`, code có thể gán lại từ ticker xuất hiện trong câu hỏi.

## Bước 4: Company Enrichment / Resolution

Expansion có 2 đường resolve công ty.

Nếu có explicit ticker:

```python
search_company_by_stock_symbol(company_code)
```

dùng để bổ sung `company_name`.

Nếu chỉ có tên công ty:

```python
search_company_candidates(company_name)
```

dùng để lấy danh sách candidate. Sau đó Expansion gọi LLM với:

```python
COMPANY_RESOLUTION_SYSTEM_PROMPT
```

để chọn đúng:

```json
{
  "company_code": "AAA",
  "company_name": "Công ty Cổ phần Nhựa An Phát Xanh"
}
```

Hàm liên quan:

```python
_enrich_scope_entities(...)
_enrich_entity_from_code(...)
_resolve_entity_from_name(...)
_resolve_company(...)
```

Lưu ý: `_reject_inferred_entity_codes()` sẽ xóa `company_code` nếu ticker đó không xuất hiện rõ trong câu hỏi. Mục tiêu là tránh LLM tự suy diễn mã chứng khoán.

## Bước 5: Entity Planning

Sau khi có entity scope đã enrich, Expansion gọi LLM cho từng entity.

Hàm liên quan:

```python
_call_entity_planning_agent(question, entity)
_validate_entity_plan_response(plan, entity_index=...)
_plan_entity(question, entity, entity_index)
```

Input gửi cho LLM:

```json
{
  "question": "Tính ROE của AAA năm 2024 trong báo cáo tài chính hợp nhất",
  "entity": {
    "company_code": "AAA",
    "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
    "report_year": 2024,
    "reporting_period": "cả năm",
    "report_type": "hợp nhất"
  },
  "supported_metrics": ["..."]
}
```

`supported_metrics` được lấy từ:

```python
list_supported_metrics()
```

Hàm này đọc danh sách metric từ `Test/tools/calculator.py` thông qua `Test/tools/formula_plan_registry.py`. Vì vậy calculator tool và formula plan dùng chung một nguồn metadata.

Output LLM bắt buộc có đúng 5 field:

```json
{
  "intent": "calculate",
  "metric_key": "roe",
  "search_focus": "lợi nhuận ròng và vốn chủ sở hữu",
  "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu"],
  "reason": "ROE cần lợi nhuận sau thuế và vốn chủ sở hữu bình quân."
}
```

Validation hiện tại:

- `intent` phải thuộc `search`, `calculate`, `other`.
- Nếu `intent = calculate`, `metric_key` bắt buộc khác null.
- Nếu `intent != calculate`, `metric_key` bắt buộc là null.
- Nếu `intent` là `search` hoặc `calculate`, `search_focus` bắt buộc có nội dung.
- Nếu `intent` là `search` hoặc `calculate`, `keywords` bắt buộc là list non-empty.

## Bước 6: Calculator Metadata / Formula Plan Adapter

Nếu entity plan có:

```json
{
  "intent": "calculate",
  "metric_key": "roe"
}
```

Expansion gọi adapter:

```python
get_formula_plan("roe")
```

Nếu metric không được hỗ trợ, `get_formula_plan()` raise `FormulaPlanError`, sau đó Expansion raise `QueryExpansionError`.

Nguồn dữ liệu thật nằm ở:

```python
Test/tools/calculator.py
CALCULATOR_TOOL_METADATA
```

`Test/tools/formula_plan_registry.py` chỉ còn vai trò adapter:

- Normalize alias metric.
- Trả formula plan đã loại field nội bộ như `aliases`.
- Đảm bảo `tool_name` trong metadata thật sự tồn tại trong `SOLVING_TOOLS_BY_NAME`.

Ví dụ formula plan:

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
    },
    {
      "name": "beginning_equity",
      "description": "vốn chủ sở hữu đầu kỳ",
      "search_terms": ["vốn chủ sở hữu đầu năm", "vốn chủ sở hữu đầu kỳ"],
      "required": true
    },
    {
      "name": "ending_equity",
      "description": "vốn chủ sở hữu cuối kỳ",
      "search_terms": ["vốn chủ sở hữu cuối năm", "vốn chủ sở hữu cuối kỳ"],
      "required": true
    }
  ]
}
```

LLM chỉ chọn `metric_key`; công thức, tool tính toán và operands đến từ registry.

## Bước 7: Tạo Retrieval Plan

Với `intent = calculate`, retrieval plan được tạo bằng:

```python
_retrieval_plan_from_formula(formula_plan)
```

Logic:

- Gom `operands[].description` để tạo semantic query mặc định.
- Gom toàn bộ `operands[].search_terms` để tạo keywords.
- Set `required_chunk_type = "table"`.

Sau đó code hiện tại cho phép `search_focus` từ LLM ghi đè `semantic_query`:

```python
if raw_plan["search_focus"]:
    retrieval_plan["semantic_query"] = raw_plan["search_focus"]
```

Vì vậy với calculate:

```text
retrieval_plan.keywords: chủ yếu từ formula registry
retrieval_plan.semantic_query: có thể là search_focus do LLM sinh
retrieval_plan.required_chunk_type: table
```

Với `intent = search`, retrieval plan được tạo trực tiếp từ LLM plan:

```json
{
  "semantic_query": "<raw_plan.search_focus>",
  "keywords": ["<raw_plan.keywords>"],
  "required_chunk_type": "table | text | null"
}
```

`required_chunk_type` được suy luận bằng:

```python
infer_required_chunk_type(
    intent="search",
    semantic_query=raw_plan["search_focus"],
    keywords=raw_plan["keywords"],
)
```

Với `intent = other`, retrieval plan là rỗng:

```json
{
  "semantic_query": "",
  "keywords": [],
  "required_chunk_type": null
}
```

## Bước 8: Tạo Entity Output

Entity scope sau planning được chuyển thành entity đầy đủ bằng:

```python
_entity_from_plan(entity, plan)
```

Output entity có schema:

```json
{
  "company_code": "AAA",
  "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
  "report_year": 2024,
  "reporting_period": "cả năm",
  "report_type": "hợp nhất",
  "key": {
    "semantic_query": "lợi nhuận ròng và vốn chủ sở hữu",
    "keywords": [
      "lợi nhuận sau thuế",
      "lãi sau thuế",
      "vốn chủ sở hữu đầu năm",
      "vốn chủ sở hữu đầu kỳ",
      "vốn chủ sở hữu cuối năm",
      "vốn chủ sở hữu cuối kỳ"
    ]
  },
  "need_calculate": true
}
```

`need_calculate` được set bằng:

```python
plan["intent"] == "calculate"
```

## Bước 9: Aggregate Intent

Top-level intent được tạo từ tất cả entity plans:

```python
_aggregate_intent(entity_plans)
```

Quy tắc:

- Nếu có ít nhất một entity `calculate`, top-level `intent = calculate`.
- Nếu không có calculate nhưng có `search`, top-level `intent = search`.
- Nếu tất cả là `other`, top-level `intent = other`.

## Output Contract

Final output của `expand_query()`:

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
        "semantic_query": "lợi nhuận ròng và vốn chủ sở hữu",
        "keywords": [
          "lợi nhuận sau thuế",
          "lãi sau thuế",
          "vốn chủ sở hữu đầu năm",
          "vốn chủ sở hữu đầu kỳ",
          "vốn chủ sở hữu cuối năm",
          "vốn chủ sở hữu cuối kỳ"
        ]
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
      "formula_plan": {
        "metric": "roe",
        "display_name": "ROE",
        "tool_name": "calculate_roe",
        "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
        "result_unit": "%",
        "operands": []
      },
      "retrieval_plan": {
        "semantic_query": "lợi nhuận ròng và vốn chủ sở hữu",
        "keywords": [
          "lợi nhuận sau thuế",
          "lãi sau thuế",
          "vốn chủ sở hữu đầu năm",
          "vốn chủ sở hữu đầu kỳ",
          "vốn chủ sở hữu cuối năm",
          "vốn chủ sở hữu cuối kỳ"
        ],
        "required_chunk_type": "table"
      },
      "reason": "ROE cần lợi nhuận sau thuế và vốn chủ sở hữu bình quân."
    }
  ]
}
```

## Tool/Skill Đang Dùng

Expansion hiện dùng:

- `chat_json` cho entity extraction.
- `chat_json` cho entity planning.
- `chat_json` cho company resolution khi có nhiều company candidates.
- `search_company_by_stock_symbol`.
- `search_company_candidates`.
- `list_supported_metrics`.
- `get_formula_plan`.
- `get_calculator_metric_specs` gián tiếp qua formula registry.
- `infer_required_chunk_type`.

## Tương Tác Với Retrieval

Retrieval hiện có thể đọc:

- `entities[].key.semantic_query`
- `entities[].key.keywords`
- `entities[].need_calculate`
- `entity_plans[].formula_plan`
- `entity_plans[].retrieval_plan`

Với calculate, Retrieval có thể tạo task theo từng operand trong:

```text
entity_plans[].formula_plan.operands
```

## Lưu Database

Expansion Agent không tự ghi database.

Việc persist do API wrapper hoặc orchestrator thực hiện:

- `agent_runs.output_json` lưu full Expansion output.
- `expansion_outputs` lưu từng row theo entity/plan.

`expansion_outputs` hiện dùng:

```text
output_id
session_id
agent_run_id
entity_index
output_type = entity | plan
status = pending | processing | completed | failed | skipped
output_json
created_at
```

Không còn `output_type = final`.

## Giới Hạn Hiện Tại

- Expansion vẫn tạo `retrieval_plan`, nên còn trộn một phần trách nhiệm với Retrieval.
- Với calculate, `retrieval_plan.semantic_query` có thể bị LLM `search_focus` ghi đè.
- `entity_plans` chưa được validate sâu bằng schema riêng; chỉ kiểm tra là list ở final validation.
- Mixed intent theo từng entity đã có contract, nhưng route downstream chủ yếu vẫn dựa vào top-level `intent`.
