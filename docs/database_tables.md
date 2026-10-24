# Database Tables

Tài liệu này mô tả schema artifact của workflow. Agent không truy cập trực tiếp database; orchestrator, API wrapper và storage repository chịu trách nhiệm tạo session, lưu input/output agent, evidence và kết quả tính toán. Các bảng review/feedback cũ vẫn được giữ để bảo toàn dữ liệu nhưng hiện không có Reviewer ghi dữ liệu mới.

## Tổng Quan

```text
sessions
  -> agent_runs
  -> expansion_outputs
  -> evidence
  -> retrieval_hits
  -> calculations
  -> calculation_evidence
  -> tool_calls
  -> reviews
  -> review_findings
  -> feedback_memories
```

| Bảng | Vai trò |
| --- | --- |
| `sessions` | Lưu một phiên workflow/câu hỏi chính. |
| `agent_runs` | Lưu từng lần chạy agent. |
| `expansion_outputs` | Lưu output theo từng entity của Expansion: `entity`, `plan`. |
| `evidence` | Lưu chunks được Retrieval chọn làm bằng chứng. |
| `retrieval_hits` | Lưu điểm/rank của từng chunk Retrieval. |
| `calculations` | Lưu kết quả Solving. |
| `calculation_evidence` | Nối calculation với evidence đã dùng. |
| `tool_calls` | Lưu log gọi tool. |
| `reviews` | Lưu kết quả Reviewer. |
| `review_findings` | Lưu từng finding của Reviewer. |
| `feedback_memories` | Lưu memory/feedback có thể tái sử dụng. |

## `sessions`

| Cột | Ý nghĩa |
| --- | --- |
| `session_id` | ID duy nhất của session. |
| `thread_id` | ID logic của workflow/hội thoại. Hiện đang unique. |
| `user_question` | Câu hỏi gốc. |
| `status` | `created`, `running`, `completed`, `blocked`, `failed`, `cancelled`. |
| `final_answer` | Câu trả lời cuối cùng. |
| `created_at` | Thời điểm tạo. |
| `updated_at` | Thời điểm cập nhật. |

## `agent_runs`

| Cột | Ý nghĩa |
| --- | --- |
| `run_id` | ID lần chạy agent. |
| `session_id` | Session chứa run. |
| `agent_name` | `expansion`, `retrieval`, `solving`, `reviewer`, ... |
| `round_no` | Số vòng chạy. |
| `status` | `running`, `completed`, `failed`, `skipped`. |
| `input_json` | Input truyền vào agent. |
| `output_json` | Output agent trả ra. |
| `error_json` | Lỗi nếu run fail. |
| `started_at` | Thời điểm bắt đầu. |
| `finished_at` | Thời điểm kết thúc. |

Full output của Expansion nằm ở `agent_runs.output_json` với `agent_name = 'expansion'`.

## `expansion_outputs`

Bảng này theo dõi output theo từng entity để phục vụ luồng entity-by-entity.

| Cột | Ý nghĩa |
| --- | --- |
| `output_id` | ID bản ghi. |
| `session_id` | Session chứa output. |
| `agent_run_id` | Run Expansion sinh ra output. |
| `entity_index` | Index của entity trong `expansion_output.entities`. |
| `output_type` | `entity` hoặc `plan`. |
| `status` | `pending`, `processing`, `completed`, `failed`, `skipped`. |
| `output_json` | Payload JSON. |
| `created_at` | Thời điểm tạo. |

Quy ước:

- Mỗi entity có một row `output_type = entity`.
- Mỗi entity plan có một row `output_type = plan`.
- Không còn `output_type = final`.
- Full Expansion output đọc từ `agent_runs.output_json`.

Ví dụ query lấy cặp entity/plan:

```sql
SELECT *
FROM expansion_outputs
WHERE session_id = '...'
  AND agent_run_id = '...'
  AND entity_index = 0
ORDER BY output_type;
```

## `evidence`

Lưu chunks được Retrieval chọn ra.

| Cột | Ý nghĩa |
| --- | --- |
| `evidence_id` | ID evidence. |
| `session_id` | Session chứa evidence. |
| `retrieval_run_id` | Run Retrieval sinh evidence. |
| `document_id` | ID tài liệu nguồn. |
| `chunk_id` | ID chunk trong graph. |
| `source` | Đường dẫn/nguồn tài liệu. |
| `company_code` | Mã công ty. |
| `company_name` | Tên công ty. |
| `report_year` | Năm báo cáo. |
| `reporting_period` | Kỳ báo cáo. |
| `report_type` | Loại báo cáo. |
| `chunk_type` | `text` hoặc `table`. |
| `raw_text` | Nội dung gốc của chunk. |
| `table_description` | Mô tả bảng nếu có. |
| `table_unit` | Đơn vị bảng nếu có. |
| `section_title` | Tiêu đề section. |
| `subsection_title` | Tiêu đề subsection. |
| `page_start` | Trang bắt đầu. |
| `page_end` | Trang kết thúc. |
| `created_at` | Thời điểm lưu. |

## `retrieval_hits`

Lưu ranking/debug cho chunk Retrieval.

| Cột | Ý nghĩa |
| --- | --- |
| `hit_id` | ID hit. |
| `session_id` | Session chứa hit. |
| `retrieval_run_id` | Run Retrieval sinh hit. |
| `evidence_id` | Evidence tương ứng. |
| `entity_json` | Entity dùng để truy vấn chunk. |
| `vector_score` | Điểm vector similarity. |
| `vector_rank` | Rank vector. |
| `keyword_score` | Số keyword match. |
| `keyword_rank` | Rank keyword. |
| `rrf_score` | Điểm fusion. |
| `created_at` | Thời điểm lưu. |

## `calculations`

Lưu kết quả tính toán từ Solving.

| Cột | Ý nghĩa |
| --- | --- |
| `calculation_id` | ID calculation. |
| `session_id` | Session chứa calculation. |
| `solving_run_id` | Run Solving. |
| `metric` | Chỉ số được tính. |
| `formula` | Công thức đã dùng. |
| `inputs_json` | Arguments/input số liệu. |
| `result_value` | Kết quả. |
| `result_unit` | Đơn vị kết quả. |
| `status` | `calculated`, `needs_data`, `error`. |
| `missing_fields_json` | Các field thiếu nếu có. |
| `created_at` | Thời điểm lưu. |

## `calculation_evidence`

Nối calculation với evidence đã dùng.

| Cột | Ý nghĩa |
| --- | --- |
| `calculation_id` | Calculation được trích dẫn. |
| `evidence_id` | Evidence được dùng. |
| `field_name` | Argument/input được evidence chứng minh. |

## `tool_calls`

Lưu log gọi tool trong workflow.

| Cột | Ý nghĩa |
| --- | --- |
| `tool_call_id` | ID tool call. |
| `session_id` | Session chứa tool call. |
| `run_id` | Agent run gọi tool. |
| `tool_name` | Tên tool. |
| `arguments_json` | Tham số. |
| `result_json` | Kết quả. |
| `status` | `running`, `succeeded`, `failed`. |
| `error_json` | Lỗi nếu có. |
| `created_at` | Thời điểm tạo. |
| `finished_at` | Thời điểm kết thúc. |

## `reviews` Và `review_findings`

`reviews` lưu kết quả tổng thể của Reviewer:

| Cột | Ý nghĩa |
| --- | --- |
| `review_id` | ID review. |
| `session_id` | Session chứa review. |
| `review_run_id` | Run Reviewer. |
| `verdict` | `accept`, `revise`, `blocked`. |
| `summary` | Tóm tắt review. |
| `created_at` | Thời điểm lưu. |

`review_findings` lưu từng vấn đề cụ thể:

| Cột | Ý nghĩa |
| --- | --- |
| `finding_id` | ID finding. |
| `review_id` | Review chứa finding. |
| `category` | Loại vấn đề. |
| `severity` | `blocking` hoặc `warning`. |
| `description` | Mô tả. |
| `action` | Hành động đề xuất. |
| `finding_json` | Payload đầy đủ. |
| `created_at` | Thời điểm lưu. |

## `feedback_memories`

Lưu memory/feedback có thể tái sử dụng.

| Cột | Ý nghĩa |
| --- | --- |
| `memory_id` | ID memory. |
| `session_id` | Session liên quan nếu scope là session. |
| `source_finding_id` | Finding sinh ra memory nếu có. |
| `scope` | `session` hoặc `global`. |
| `status` | `candidate`, `approved`, `rejected`, `superseded`. |
| `version` | Version. |
| `content_json` | Nội dung memory. |
| `approved_at` | Thời điểm duyệt. |
| `created_at` | Thời điểm tạo. |

## Ghi Chú

- Payload có cấu trúc dùng kiểu `JSON`.
- Timestamp dùng `DATETIME(3)`.
- Foreign key dùng InnoDB.
- Test data có thể xóa qua `POST /dev/clear-database`.
