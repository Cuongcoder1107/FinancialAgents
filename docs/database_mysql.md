# MySQL Storage Hiện Tại

## Vai Trò

`storage/` là lớp persistence/session memory. Lớp này phục vụ orchestrator, API wrapper và memory tools sau này; agent không tự mở database.

## Cấu Hình

Storage dùng MySQL qua các biến trong `.env` ở thư mục gốc dự án:

```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=financial_agent_memory
MYSQL_USER=root
MYSQL_PASSWORD=...
MYSQL_CHARSET=utf8mb4
```

Database nên dùng `utf8mb4` để lưu tiếng Việt.

## File Chính

- `database.py`: schema MySQL, `initialize_database()`, `connect_database()`.
- `repositories.py`: repository thao tác artifact nghiệp vụ.
- `__init__.py`: export API storage.

## Schema Hiện Có

`database.py` tạo các bảng:

- `sessions`
- `agent_runs`
- `expansion_outputs`
- `evidence`
- `retrieval_hits`
- `calculations`
- `calculation_evidence`
- `tool_calls`
- `reviews`
- `review_findings`
- `feedback_memories`

## Repository Hiện Có

`ArtifactRepository` hỗ trợ:

```python
create_session(...)
update_session_status(...)
get_session(...)
clear_all_data(...)

create_agent_run(...)
finish_agent_run(...)

save_expansion_output(...)
save_expansion_result(...)
update_expansion_entity_status(...)

save_retrieval_result(...)
get_evidence_by_ids(...)

save_tool_call(...)
save_calculation(...)
```

## Quy Tắc Lưu Hiện Tại

- Orchestrator ghi `sessions` và `agent_runs` cho từng node.
- Expansion full output nằm trong `agent_runs.output_json`.
- `expansion_outputs` chỉ lưu output theo từng entity:
  - `output_type = entity`
  - `output_type = plan`
- `expansion_outputs.status` theo dõi trạng thái xử lý từng entity:
  - `pending`
  - `processing`
  - `completed`
  - `failed`
  - `skipped`
- Retrieval result được lưu thành `evidence` và `retrieval_hits`.
- Solving output được lưu thành `calculations` và `calculation_evidence`.
- Các bảng `reviews`, `review_findings` và `feedback_memories` được giữ lại để
  bảo toàn dữ liệu lịch sử, nhưng hiện không có Reviewer ghi vào các bảng này.
- Không expose SQL tự do cho agent.

## Expansion Outputs

Schema logic:

```text
output_id
session_id
agent_run_id
entity_index
output_type     entity | plan
status          pending | processing | completed | failed | skipped
output_json
created_at
```

Không còn `output_type = final`. Nếu cần xem full Expansion output, đọc:

```sql
SELECT output_json
FROM agent_runs
WHERE agent_name = 'expansion'
ORDER BY started_at DESC;
```

## Retrieval Outputs

Retrieval agent hiện có output mới theo entity:

```text
results[].entity_index
results[].status
results[].evidence_groups
results[].missing_operands
```

Nhưng vẫn giữ:

```text
results[].chunks
```

để `save_retrieval_result()` tiếp tục lưu `evidence` và `retrieval_hits`.

## Xóa Dữ Liệu Test

Có thể xóa toàn bộ runtime data qua API:

```text
POST /dev/clear-database
```

Body:

```json
{
  "confirm": true
}
```

API này yêu cầu `confirm: true`, xóa các bản ghi runtime trong 11 bảng ứng dụng
MySQL và trả số bản ghi đã xóa theo từng bảng. API không drop bảng, không xóa
database/schema và không tác động tới dữ liệu Neo4j.

## Checkpoint LangGraph

LangGraph checkpoint hiện dùng `MemorySaver`, tức checkpoint chỉ nằm trong RAM. MySQL lưu artifact nghiệp vụ/audit trail, không lưu Pregel checkpoint của LangGraph.

## Giới Hạn Hiện Tại

- Repository chưa có idempotency sâu theo request ID/run ID.
- `sessions.thread_id` hiện unique.
- Orchestrator chưa lặp từng `expansion_outputs.entity_index`.
- Chưa có repository riêng cho feedback memory lifecycle.
- Chưa có retention/cleanup policy.
