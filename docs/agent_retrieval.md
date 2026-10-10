# Agent Retrieval Hiện Tại

## Vai Trò

Retrieval agent nhận một entity và plan đã được Expansion tạo, sau đó truy xuất evidence phù hợp từ Neo4j. Agent không quyết định intent, không ghi database và không gọi agent khác.

Luồng mới ưu tiên xử lý theo từng entity:

```text
entity + entity_plan
-> tạo retrieval task
-> nếu calculate: tạo task theo từng operand trong formula_plan
-> lấy outline section/chunk theo metadata entity
-> chọn chunk từ outline theo query, keywords và required_chunk_type
-> tải nội dung đầy đủ của các chunk được chọn
-> trả evidence_groups và missing_operands
```

`retrieve(expansion_output)` vẫn được giữ để tương thích với orchestrator/API cũ, nhưng bên trong sẽ tách từng `entity_index` rồi gọi `retrieve_entity_plan()`.

## File Chính

- `Test/agents/retrieval/agent.py`
- `Test/agents/retrieval/schema.py`
- `Test/skills/financial_chunk_policy.py`
- `Test/tools/chunk_retrieval.py`

## API Python Mới

```python
retrieve_entity_plan(
    {
        "question": "...",
        "entity_index": 0,
        "entity": {...},
        "entity_plan": {...}
    },
    top_k=5,
) -> dict
```

Với `intent = calculate`, Retrieval đọc:

```text
entity_plan.formula_plan.operands[].name
entity_plan.formula_plan.operands[].search_terms
entity_plan.retrieval_plan.required_chunk_type
```

Sau đó tạo một evidence group cho từng operand.

## API Python Tương Thích Cũ

```python
retrieve(expansion_output, top_k=5, ...)
```

Output vẫn có `results[].chunks` để `ArtifactRepository.save_retrieval_result()` hiện tại tiếp tục lưu được `evidence`.

Ngoài ra mỗi result có thêm:

```text
results[].entity_index
results[].status
results[].evidence_groups
results[].missing_operands
```

## API HTTP

Endpoint cũ:

```text
POST /agents/retrieval
```

Nhận nguyên `expansion_output`.

Endpoint mới:

```text
POST /agents/retrieval/entity
```

Request mẫu:

```json
{
  "question": "So sánh ROE của AAA và ACB năm 2024",
  "entity_index": 0,
  "entity": {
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
  },
  "entity_plan": {
    "entity_index": 0,
    "intent": "calculate",
    "metric_key": "roe",
    "formula_plan": {
      "metric": "roe",
      "tool_name": "calculate_roe",
      "operands": [
        {
          "name": "net_income",
          "description": "lợi nhuận sau thuế",
          "search_terms": ["lợi nhuận sau thuế", "lãi sau thuế"],
          "required": true
        }
      ]
    },
    "retrieval_plan": {
      "semantic_query": "ROE của AAA năm 2024",
      "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu"],
      "required_chunk_type": "table"
    }
  }
}
```

## Output Mới Theo Entity

```json
{
  "entity_index": 0,
  "intent": "calculate",
  "status": "retrieved",
  "entity": {},
  "evidence_groups": [
    {
      "purpose": "operand",
      "operand_name": "net_income",
      "query": {
        "semantic_query": "lợi nhuận sau thuế AAA 2024",
        "keywords": ["lợi nhuận sau thuế", "lãi sau thuế"],
        "required_chunk_type": "table"
      },
      "chunks": []
    }
  ],
  "missing_operands": [],
  "debug": {
    "task_count": 1,
    "total_chunks": 3
  }
}
```

`status = needs_evidence` khi có operand không tìm được chunk nào.

## Tool Layer

`Test/tools/chunk_retrieval.py` chứa Neo4j adapter:

- `connect_neo4j()`
- `query_document_outline()`
- `query_entity_chunks_by_source_ids()`

Outline chứa tiêu đề section/subsection, loại chunk, preview của chunk text hoặc mô tả bảng. Retrieval chọn các chunk phù hợp từ outline rồi mới tải nội dung đầy đủ. `required_chunk_type` tiếp tục lọc `text`/`table` nếu được chỉ định.

## Chọn chunk

Việc chọn chunk dùng tín hiệu trong outline:

- điểm ưu tiên bảng theo operand với calculate;
- khớp keywords và semantic query với section/subsection, preview text hoặc mô tả bảng;
- giới hạn theo `top_k` cho query thông thường; calculate chọn tối đa một bảng cho mỗi operand.

Mọi intent đều sử dụng outline. Nếu outline không chọn được chunk, nhóm evidence để trống và status là `needs_evidence`; không fallback sang embedding/vector hoặc keyword ranking trên toàn bộ chunks. Lỗi truy vấn outline được trả thành lỗi Retrieval.

Với calculate flow, chunks cũng được flatten lại thành `results[].chunks` để tương thích storage cũ. Chunk trùng giữa nhiều operand được merge và có `matched_operands`.

## Tương Tác Storage

Retrieval không ghi storage. Orchestrator hoặc API wrapper chịu trách nhiệm:

- tạo `agent_runs`;
- lưu retrieval output vào `agent_runs.output_json`;
- gọi `save_retrieval_result()` để tạo `evidence`;
- cập nhật `expansion_outputs.status` theo `entity_index` khi luồng entity-by-entity được nối.

## Giới Hạn Hiện Tại

- Orchestrator full workflow vẫn gọi `retrieve(expansion_output)` một lần, chưa lặp từng row `expansion_outputs`.
- Chưa có evidence preparation agent để chọn chính xác một evidence cho từng operand.
- Chưa có retry query theo reviewer finding.

## Cập Nhật Outline Hiện Tại

`query_document_outline()` hiện trả tree gọn để giảm context khi đưa cho Retrieval/LLM:

```json
{
  "document": {
    "document_id": "...",
    "source": "...",
    "company_code": "AAA",
    "company_name": "...",
    "report_year": 2024,
    "reporting_period": "cả năm",
    "report_type": "hợp nhất"
  },
  "sections": [
    {
      "id": "section-id",
      "title": "Tên section",
      "tables": [
        {
          "id": "table-source-chunk-id",
          "table_description": "Mô tả bảng",
          "type": "table"
        }
      ]
    }
  ]
}
```

Outline không còn truyền `subsection_title`, `preview`, `page_start`, `page_end`, `table_unit` hoặc full text. Sau khi chọn `table.id`, Retrieval mới gọi `query_entity_chunks_by_source_ids()` để lấy full chunk/table.
