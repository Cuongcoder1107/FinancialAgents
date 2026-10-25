# Retrieval Agent (LangGraph)

## Vai Trò

Retrieval agent nhận **một entity** và **plan của entity đó** (do Expansion tạo), rồi truy xuất evidence (chunk) từ Neo4j. Agent không gọi LLM, không quyết định intent, không ghi database và không gọi agent khác.

Agent là subgraph LangGraph độc lập, tự chứa state, skill (policy), tool, validator và node. Embedding và Neo4j được inject nên test được bằng fake.

## Cấu Trúc Thư Mục

```text
langgraph_agents/retrieval/
  graph.py          build_retrieval_graph(), retrieve_entity()
  nodes.py          build_tasks, fan_out_tasks, retrieve_task, collect, route_after_collect, broaden
  state.py          RetrievalInput, RetrievalOutput, RetrievalState, RetrieveTaskInput
  validators.py     validate_input, clean_keywords, build_tasks
  tools.py          @tool embed_queries, @tool fetch_entity_chunks
  embedding.py      client embedding (OpenAI-compatible)
  neo4j_store.py    truy vấn chunk, driver dùng chung, cache
  ranking.py        cosine_similarity, rank_chunks (weighted RRF)
  errors.py         RetrievalError
  skills/ranking_policy.py   hằng số và RETRIEVAL_POLICY
langgraph_agents/integration/expansion_retrieval.py   graph ghép Expansion -> Retrieval
```

## Luồng

```text
START -> build_tasks -> [Send] retrieve_task xN -> collect -> END
                              ^                        |
                              +------- broaden <-------+  (thiếu evidence và còn lượt retry)
```

1. **build_tasks**: validate input rồi tạo task.
   - `calculate`: mỗi operand trong `formula_plan` thành một task (`task_id = "operand:<tên>"`), loại chunk yêu cầu mặc định là `table`.
   - `search`: một task `query` từ `semantic_query`, `keywords`, `required_chunk_type` của plan.
2. **fan_out_tasks**: dùng `Send` chạy song song `retrieve_task` cho các task chưa có chunk.
3. **retrieve_task**:
   - tool `embed_queries` lấy vector của `semantic_query`;
   - tool `fetch_entity_chunks` lấy chunk đúng entity (công ty, năm, kỳ, loại báo cáo, loại chunk yêu cầu);
   - xếp hạng bằng weighted RRF của điểm vector (cosine) và BM25, lấy `top_k` (mặc định 5, RRF k=60, trọng số 0.5/0.5);
   - với table chunk, BM25 tính trên từng dòng từ `table_rows_json` (`label`, `code`, `cells`); chunk có dòng khớp từ khóa/đồng nghĩa được ưu tiên trước các chunk chỉ khớp nội dung chung và dòng khớp trả về trong `matched_table_rows`, kèm giá trị theo cột nếu `table_header_json` có sẵn;
   - truy vấn “tổng tài sản” mở rộng thêm cụm “tổng cộng tài sản” để khớp nhãn báo cáo.
   - ghi vào `groups`, gộp theo `task_id` bằng reducer `merge_dicts`.
4. **collect**: dựng `result`. Operand không có chunk thì `status = needs_evidence`.
5. **route_after_collect**: nếu `needs_evidence`, còn lượt (`max_retries=1`) và có task bị ràng buộc loại chunk mà không có kết quả thì sang **broaden**, ngược lại kết thúc.
6. **broaden**: đặt `required_chunk_type = None` cho các task đó rồi chạy lại `retrieve_task` chỉ cho task còn thiếu.

## Contract

Đầu vào:

```json
{
  "question": "...",
  "entity_index": 0,
  "entity": {"company_code": "AAA", "company_name": "...", "report_year": 2024,
             "reporting_period": "cả năm", "report_type": "hợp nhất"},
  "entity_plan": {"intent": "calculate|search", "formula_plan": {...},
                  "retrieval_plan": {"semantic_query": "...", "keywords": [], "required_chunk_type": "table"}}
}
```

Đầu ra:

```json
{
  "entity_index": 0, "intent": "calculate", "status": "retrieved | needs_evidence",
  "entity": {...},
  "evidence_groups": [{"purpose": "...", "operand_name": "net_income", "query": {...}, "chunks": [...]}],
  "missing_operands": [],
  "debug": {"task_count": 3, "total_chunks": 15, "attempts": 1}
}
```

## Lỗi

- Lỗi Neo4j hoặc embedding thành `RetrievalError`. API trả HTTP 422.
- Trong graph ghép, `retrieve_entity` bắt `RetrievalError` và trả kết quả `status = "failed"` kèm `error` cho entity đó, không làm hỏng các entity khác.

## Graph Ghép Expansion -> Retrieval

`build_expansion_retrieval_graph()`: `expand -> retrieve_entity (lặp tuần tự theo cursor) -> finalize`.

- `build_work_queue` ghép từng plan search/calculate với entity tương ứng, giữ `entity_index` gốc.
- Intent `other` hoặc không có entity thì đi thẳng `finalize`.
- Đầu ra: `{question, intent, direct_response, expansion, retrievals[]}`.

## Cách Chạy

```powershell
cd VietFinDocAgent
..\.venv\Scripts\python.exe -m unittest test-cases.langgraph_agents.test_retrieval_graph
..\.venv\Scripts\python.exe -m uvicorn main.app:app --port 8000
```

API test (LLM, embedding và Neo4j thật):

- `POST /agents/retrieval`: nhận `question`, `entity_index`, `entity`, `entity_plan`, `top_k`, `include_trace`.
- `POST /pipelines/expansion-retrieval`: nhận `question`, `include_trace`.

Đã kiểm tra thật với AAA: ROE tạo 3 task operand và lấy 15 chunk; doanh thu thuần lấy 5 chunk.

## Mức Tuân Thủ LangGraph và Hạn Chế

Đạt: StateGraph có schema input/output/state, `Send` fan-out với reducer, conditional edge cho vòng retry, `@tool`, DI, test độc lập.

Chưa có:

- Không có ReAct loop (`bind_tools`/`ToolNode`); đây là pipeline xác định vì agent không gọi LLM.
- Không có `messages` và checkpointer (checkpointer dành cho supervisor).
- Chọn chunk chỉ dựa vào vector và từ khóa, nên `beginning_equity` và `ending_equity` đang nhận cùng chunk.
- Mỗi task gọi embedding một lần, chưa gộp batch.
- Cache chunk `lru_cache(8)` có thể cũ nếu dữ liệu đổi khi server đang chạy.
- `table_header_json` chỉ có trên dữ liệu được import lại sau khi bật lưu header; với dữ liệu cũ, Retrieval vẫn tìm và trả các dòng cấu trúc nhưng không gắn được nhãn cột cho các giá trị.
- Bảng đồng nghĩa truy vấn hiện được quản lý trong `retrieval/ranking.py` và còn giới hạn ở các alias đã khai báo tường minh.
