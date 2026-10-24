# Orchestrator hiện tại

## Vai trò

`Test/orchestrator/` hiện đã có LangGraph workflow base để nối các agent theo luồng runtime. Orchestrator là lớp điều phối duy nhất: tạo session, gọi agent theo thứ tự, lưu artifact vào MySQL qua `storage`, route theo output và tạo câu trả lời cuối.

Agent không tự gọi agent khác và không tự mở database.

## File chính

- `Test/orchestrator/state.py`: khai báo `OrchestratorState` bằng `TypedDict`.
- `Test/orchestrator/graph.py`: build và chạy LangGraph.
- `Test/orchestrator/__init__.py`: export API chính.

API hiện có:

```python
from orchestrator.graph import (
    build_graph,
    build_expansion_retrieval_graph,
    build_expansion_retrieval_solving_graph,
    run_financial_workflow,
    run_expansion_retrieval_pipeline,
    run_expansion_retrieval_solving_pipeline,
)
```

## Luồng base đã implement

```text
START
-> initialize
-> expand
-> retrieve
-> solve      nếu intent=calculate
-> review
-> finalize
-> END
```

Retrieval agent hiện đã có API mới `retrieve_entity_plan()` và endpoint `/agents/retrieval/entity` để xử lý từng cặp `entity + entity_plan`. Tuy nhiên LangGraph full workflow hiện vẫn gọi wrapper tương thích cũ `retrieve(expansion_output)` một lần cho toàn output Expansion. Bước nâng cấp tiếp theo là cho orchestrator lặp từng `expansion_outputs.entity_index`, gọi Retrieval theo entity, rồi cập nhật `expansion_outputs.status`.

## Pipeline Graphs

Ngoài full workflow, orchestrator có hai graph rút gọn để test và debug từng đoạn luồng:

```text
Expansion + Retrieval:
START -> initialize -> expand -> retrieve -> finalize -> END
```

```text
Expansion + Retrieval + Solving:
START -> initialize -> expand -> retrieve -> solve -> finalize -> END
```

Hai graph này vẫn dùng node chuẩn của orchestrator, vẫn tạo `session`, `agent_runs`, lưu output Expansion, lưu evidence và lưu calculation khi có. FastAPI không tự nối agent tuần tự ở tầng API, mà gọi các hàm `run_expansion_retrieval_pipeline()` và `run_expansion_retrieval_solving_pipeline()`.

Luồng trong hai integration graph hiện tại:

- `Expansion.intent == other` hoặc không có entity -> `finalize`.
- Expansion + Retrieval: xử lý entity theo thứ tự, tạo answer cho entity có intent
  `search`, rồi finalize.
- Expansion + Retrieval + Solving: entity `calculate` đi qua Solving trước khi
  tạo answer; entity `search` đi thẳng từ Retrieval sang answer generation.
- Reviewer hiện đã được gỡ; không có review loop, routing theo verdict hay
  supplemental retrieval. Kết quả pipeline có `review_status=not_reviewed` để
  API client nhận biết answer chưa được kiểm định.

## Persistence hiện tại

Orchestrator dùng `ArtifactRepository` trong `Test/storage/repositories.py` để lưu:

- `sessions`
- `agent_runs`
- `evidence`
- `retrieval_hits`
- `calculations`
- `calculation_evidence`

Schema review/feedback cũ vẫn tồn tại để bảo toàn dữ liệu lịch sử; pipeline hiện
tại không ghi review mới.

LangGraph checkpoint hiện dùng `MemorySaver`. Checkpoint chỉ nằm trong RAM, còn artifact nghiệp vụ vẫn lưu MySQL. Với workflow request-response hiện tại, cách này đủ cho base runtime. Nếu sau này cần resume chính xác sau khi process chết, có thể bổ sung MySQL checkpointer hoặc cơ chế resume riêng.

## Logging

`graph.py` đã có logger runtime cho:

- build/start/finish workflow
- enter/exit từng node
- tạo `agent_run`
- số evidence/calculation đã lưu
- routing sau mỗi node
- exception khi node fail

Logger không ghi raw evidence, prompt hoặc payload lớn.

## Giới hạn hiện tại

- Chưa có persistent checkpointer cho LangGraph.
- Chưa có resume/idempotency sâu theo từng run nếu process chết giữa node.
- Chưa nối entity-by-entity loop trong LangGraph dù Retrieval agent đã hỗ trợ `retrieve_entity_plan()`.
- Reviewer-driven re-expansion/retrieval chưa được tích hợp lại.
- Câu trả lời cuối trong `finalize` còn base, chưa có agent tổng hợp answer riêng.
- Answer Generation hiện có trong integration pipeline nhưng kết quả chưa qua
  Reviewer.
