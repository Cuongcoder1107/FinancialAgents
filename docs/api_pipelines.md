# Pipeline APIs

Các API này dùng để test từng đoạn pipeline ngắn hơn full workflow. Dù chỉ chạy một phần luồng, chúng vẫn đi qua LangGraph trong `Test/orchestrator/graph.py`, không gọi agent tuần tự trực tiếp trong FastAPI.

FastAPI chỉ nhận request, truyền options vào dependency của orchestrator, gọi graph tương ứng và map state cuối thành response.

## Expansion + Retrieval

Endpoint:

```text
POST /pipeline/expansion-retrieval
```

LangGraph function:

```python
run_expansion_retrieval_pipeline(...)
```

Graph:

```text
START
-> initialize
-> expand
-> retrieve   nếu Expansion có entity và intent không phải other
-> finalize
-> END
```

Request body:

```json
{
  "question": "So sánh ROE của AAA và ACB năm 2024 trong báo cáo tài chính hợp nhất",
  "top_k": 5,
  "vector_weight": 0.5,
  "keyword_weight": 0.5
}
```

Artifact được lưu:

- `sessions`
- `agent_runs` cho Expansion và Retrieval
- `expansion_outputs` với `output_type=entity` và `output_type=plan`
- `evidence`
- `retrieval_hits`

Response chính:

```json
{
  "session_id": "...",
  "thread_id": "...",
  "status": "completed",
  "expansion_run_id": "...",
  "retrieval_run_id": "...",
  "solving_run_id": null,
  "evidence_ids": [],
  "calculation_ids": [],
  "expansion": {},
  "retrieval": {},
  "solving": null,
  "db_path": "mysql://..."
}
```

## Expansion + Retrieval + Solving

Endpoint:

```text
POST /pipeline/expansion-retrieval-solving
```

LangGraph function:

```python
run_expansion_retrieval_solving_pipeline(...)
```

Graph:

```text
START
-> initialize
-> expand
-> retrieve   nếu Expansion có entity và intent không phải other
-> solve      nếu Expansion.intent = calculate
-> finalize
-> END
```

Request body:

```json
{
  "question": "Tính ROE của AAA năm 2024 trong báo cáo tài chính hợp nhất",
  "top_k": 5,
  "vector_weight": 0.5,
  "keyword_weight": 0.5
}
```

Artifact được lưu:

- `sessions`
- `agent_runs` cho Expansion, Retrieval và Solving
- `expansion_outputs` với `output_type=entity` và `output_type=plan`
- `evidence`
- `retrieval_hits`
- `calculations` nếu Solving trả về `calculated`, `needs_data`, `error` hoặc `unsupported`
- `calculation_evidence` nếu output Solving có citation hợp lệ

Response chính:

```json
{
  "session_id": "...",
  "thread_id": "...",
  "status": "completed",
  "expansion_run_id": "...",
  "retrieval_run_id": "...",
  "solving_run_id": "...",
  "evidence_ids": [],
  "calculation_ids": [],
  "expansion": {},
  "retrieval": {},
  "solving": {},
  "db_path": "mysql://..."
}
```

## Ghi Chú

- Hai endpoint này vẫn lưu dữ liệu vào MySQL như full workflow.
- Nếu `Expansion.intent = other`, Retrieval và Solving sẽ bị bỏ qua.
- Nếu `Expansion.intent = search`, endpoint thứ hai chỉ chạy Expansion + Retrieval rồi `finalize`, không gọi Solving.
- Reviewer hiện đang được triển khai lại; các pipeline rút gọn trả answer nháp
  chưa qua bước review. Trường `result.review_status` có giá trị
  `not_reviewed` trong thời gian này.
- LangGraph checkpoint hiện dùng `MemorySaver`; MySQL lưu artifact nghiệp vụ, không lưu checkpoint nội bộ của LangGraph.
