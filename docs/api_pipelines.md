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
POST /pipelines/expansion-retrieval-solving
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
- Pipeline `expansion-retrieval-solving` đã chạy Answer Generation và Reviewer
  deterministic cho từng entity, với retry giới hạn theo issue feedback.
  `max_review_rounds` mặc định là `2` (bao gồm lượt đầu) và chỉ endpoint này
  nhận trường đó, trong khoảng `1..5`. Endpoint
  `expansion-retrieval` không nhận cấu hình review vì chưa tích hợp Reviewer.
- Khi có nhiều entity, sau khi từng entity hoàn tất review, node Aggregate
  tổng hợp các câu trả lời đã approved cùng câu hỏi gốc. Với một entity, node
  này được bỏ qua và answer đã approved được trả trực tiếp.
- Trong response của pipeline có Reviewer, chỉ answer đã `approved` mới được
  đưa vào `result.answer`/`result.answers`; draft chưa duyệt được tách trong
  `result.draft_answers`. `result.review_status` cho biết trạng thái review,
  còn history ghi lại các lượt review/retrieval/solving. Retrieval đã merge
  evidence giữa các lượt giữ `status` cho tập evidence tích lũy và
  `latest_retrieval_status` cho trạng thái của lần Retrieval gần nhất.
- `result.citations` giữ citations của các câu trả lời entity đã approved;
  Aggregate chỉ được cung cấp nội dung/citations đã duyệt và không tự tạo
  citation mới. Nếu một entity unresolved, Aggregate được hướng dẫn nêu rõ
  phần chưa xác minh, không dùng draft chưa duyệt. `result.final_answer_review_status`
  là `not_reviewed` với câu trả lời tổng hợp vì Reviewer hiện đánh giá từng entity,
  chưa review lại nội dung do Aggregate tạo.
- LangGraph checkpoint hiện dùng `MemorySaver`; MySQL lưu artifact nghiệp vụ, không lưu checkpoint nội bộ của LangGraph.
