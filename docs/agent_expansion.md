# Expansion Agent (LangGraph)

## Vai Trò

Expansion agent biến câu hỏi người dùng thành kế hoạch có cấu trúc cho các agent sau (Retrieval, Solving). Agent không truy xuất chunk báo cáo, không tính kết quả cuối và không ghi database.

Agent là một subgraph LangGraph độc lập, tự chứa toàn bộ state, skill (prompt), tool, validator và node. Có thể chạy và test riêng, sau đó gắn vào supervisor graph.

## Cấu Trúc Thư Mục

```text
Test/langgraph_agents/
  shared/                 config.py, chat_model.py, schema.py   (dùng chung nhiều agent)
  expansion/
    graph.py              build_expansion_graph(), expand_query()
    nodes.py              extract_entities, resolve_companies, fan_out_plans, plan_entity, finalize
    state.py              ExpansionInput / ExpansionOutput / ExpansionState / PlanEntityInput
    schema.py             schema entity và plan
    validators.py         validate + normalise output LLM, QueryExpansionError
    tools.py              4 @tool
    company_lookup.py     tra công ty trong Neo4j
    formula_registry.py   registry công thức (9 chỉ số)
    chunk_policy.py       chọn loại chunk (table-first)
    skills/               entity_extraction, entity_planning, company_resolution (prompt)
Test/main/app.py          FastAPI để test agent với LLM thật
Test/test-cases/langgraph_agents/test_expansion_graph.py   test với fake LLM/tool
```

## Sơ Đồ Luồng

```text
START
  │
  ▼
extract_entities ◄──┐  (validate lỗi và attempts <= max_retries: tự lặp lại)
  │  ├──────────────┘
  │  ├─ intent = other ───────────────────────────────┐
  ▼                                                   │
resolve_companies                                     │
  │                                                   │
  ▼ fan_out_plans (Send, mỗi entity một worker)       │
plan_entity ×N  (chạy song song, gộp bằng reducer)    │
  │                                                   │
  ▼                                                   ▼
finalize ◄────────────────────────────────────────────┘
  │
  ▼
END
```

## Các Node

### 1. `extract_entities`
- Dùng skill `entity_extraction`, gọi LLM ở chế độ JSON.
- Trích các entity nguyên tử: 1 công ty + 1 năm + 1 kỳ + 1 loại báo cáo. Nếu câu hỏi có nhiều công ty/năm thì tách thành nhiều entity.
- Câu hỏi không liên quan tài chính: `entities = []` kèm `direct_response`.
- `validators.validate_extraction_result` bắt buộc output đúng `{entities, direct_response}`. Nếu sai, `error` được ghi vào state và node tự lặp lại, tối đa `max_retries` (mặc định 2).
- `review_findings` và `missing_fields` (nếu upstream gửi) được đưa vào prompt.
- Cạnh điều kiện `route_after_extraction`: lặp lại, sang `resolve_companies`, hoặc sang `finalize` khi intent là `other`.

### 2. `resolve_companies`
- Loại bỏ ticker do LLM tự suy ra mà người dùng không viết.
- Tra công ty bằng tool `lookup_company_by_symbol` (theo mã) hoặc `search_companies_by_name` (theo tên, Jaccard trên Neo4j).
- Khi có nhiều ứng viên theo tên, LLM chọn bằng skill `company_resolution`.
- Điền `company_code` và `company_name` chuẩn.

### 3. `fan_out_plans`
- Hàm điều kiện trả về danh sách `Send("plan_entity", ...)`, mỗi entity một lần gửi.
- Nếu không có entity thì chuyển thẳng sang `finalize`.

### 4. `plan_entity` (song song)
- Mỗi worker xử lý một entity, dùng skill `entity_planning` để chọn:
  - `intent`: `search` hoặc `calculate`
  - `metric_key` (ví dụ `roe`, `roa`, `cash_ratio`)
  - `semantic_query`, `keywords`, `reason`
- Nếu `intent = calculate`, gọi tool `get_formula_plan_for_metric` để lấy công thức chuẩn từ registry. LLM không tự viết công thức.
- Tạo `retrieval_plan` bằng `chunk_policy` (ưu tiên bảng). Worker có retry riêng.
- Kết quả của các worker được gộp vào `entity_plans` bằng reducer `Annotated[list, add]`.

### 5. `finalize`
- Sắp xếp `entity_plans` theo `entity_index`, gắn `key` và `need_calculate` vào từng entity, tính `intent` tổng, rồi dựng `result`.

## State

| Trường | Ý nghĩa |
|---|---|
| `question`, `review_findings`, `missing_fields` | Input |
| `attempts`, `error` | Điều khiển retry |
| `intent`, `direct_response`, `entities` | Kết quả trích xuất |
| `entity_plans` | Do các worker song song ghi, gộp bằng reducer `add` |
| `result` | Output cuối |

## Tool (`@tool`)

| Tool | Mục đích |
|---|---|
| `lookup_company_by_symbol` | Tra công ty theo mã chứng khoán |
| `search_companies_by_name` | Tìm ứng viên theo tên |
| `get_formula_plan_for_metric` | Lấy formula plan từ registry |
| `list_supported_formula_metrics` | Liệt kê chỉ số hỗ trợ |

## Output Contract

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
        "semantic_query": "tìm lợi nhuận và vốn chủ sở hữu",
        "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu đầu kỳ", "vốn chủ sở hữu cuối kỳ"]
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

## API Python

```python
build_expansion_graph(
    *, llm=None, lookup_by_symbol=None, search_candidates=None,
    get_formula_plan=None, list_metrics=None, max_retries=2,
) -> CompiledStateGraph

expand_query(question, *, review_findings=None, missing_fields=None, **graph_kwargs) -> dict
```

Mọi dependency (LLM, tool) đều inject được, nên test bằng fake mà không cần mạng, Neo4j hay API key.

## Chạy Và Test

Chạy API với LLM thật, trong thư mục `Test/`:

```powershell
& "..\.venv\Scripts\python.exe" -m uvicorn main.app:app --port 8000 --reload
```

Mở `http://127.0.0.1:8000/docs`. Endpoint: `GET /health`, `POST /agents/expansion`.

Request tối thiểu chỉ cần `question`. `review_findings` và `missing_fields` là feedback tùy chọn từ upstream; các pipeline hiện tại không tạo feedback từ Reviewer. `include_trace: true` trả thêm danh sách node đã chạy. Lỗi cấu hình LLM trả 503, output không hợp lệ trả 422.

Test đơn vị với fake LLM:

```powershell
& "..\.venv\Scripts\python.exe" -m unittest test-cases.langgraph_agents.test_expansion_graph
```

## Phạm Vi Dữ Liệu Hiện Có

Dữ liệu chỉ có 8 mã: A32, AAA, AAH, AAM, AAS, AAT, AAV, ABB (năm 2015–2025, không đủ mọi năm). Mã khác như VNM, FPT không có trong hệ thống.

## Mức Độ Đạt Chuẩn LangGraph

Đã đạt:
- `StateGraph` với schema input/output/state riêng.
- Cạnh điều kiện, vòng retry, fan-out song song bằng `Send` kèm reducer.
- `@tool`, dependency injection, test độc lập.

Chưa đạt, dự kiến làm tiếp:
- `resolve_companies` vẫn do code cố định gọi tool, chưa có vòng ReAct (`bind_tools` và `ToolNode`) để LLM tự quyết định gọi tool.
- Output vẫn là JSON thủ công và validate tay, chưa dùng `with_structured_output`.
- Chưa có `messages` trong state và chưa có checkpointer (sẽ gắn ở supervisor).
- `company_lookup` mở một driver Neo4j mới cho mỗi lần gọi.
- Prompt trích xuất có thể loại nhầm câu hỏi tài chính hợp lệ khi gặp mã lạ.

## Giới Hạn

- Agent chưa nối với Retrieval, Solving, Reviewer. Tích hợp sẽ làm sau khi từng agent được test độc lập.
- Việc lưu kết quả vào MySQL (`storage/`) chưa gắn vào agent mới.
