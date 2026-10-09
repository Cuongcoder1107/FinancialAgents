# Paper Alignment Gaps

Tài liệu này ghi lại các điểm hệ thống hiện tại chưa khớp hoàn toàn với luồng trong bài báo `papers/KSE_2026_AI4EcoBiz.pdf`.

## Kết Luận Ngắn

Hệ thống hiện tại đã đi đúng khung chính:

```text
Expansion
-> Retrieval
-> Solving
-> Reviewer
-> Finalize
```

Sau refactor mới nhất, Expansion đã tiến gần paper hơn:

- trích xuất entity atomic trước;
- plan intent/metric theo từng entity;
- nếu `intent=calculate`, Expansion gọi `formula_plan_registry` để tạo formula plan deterministic;
- output có thêm `entity_plans`.

Tuy nhiên pipeline trong paper vẫn đầy đủ hơn:

```text
Expand(q, review_issues)
-> HybridRetrieve(query_set, report, graph)
-> RerankCompress(old_evidence + new_evidence)
-> SolveOrGenerate(question, formula_plan, operands, evidence)
-> Review(answer, tool_trace, evidence)
-> nếu còn issue thì quay lại retrieval round mới
```

## 1. Expansion Mới Đạt FormulaPlan Ở Mức Base

### Đã Có

Expansion hiện có:

```text
entity extraction skill
entity planning skill
company lookup tool
formula_plan_registry tool
```

Với câu calculate, LLM chỉ chọn `metric_key`, còn formula plan được tạo bằng code:

```text
metric_key = "roe"
-> get_formula_plan("roe")
-> formula_plan chuẩn
```

Output mới có:

```json
{
  "intent": "calculate",
  "entities": [],
  "entity_plans": [
    {
      "entity_index": 0,
      "intent": "calculate",
      "metric_key": "roe",
      "formula_plan": {
        "metric": "roe",
        "tool_name": "calculate_roe",
        "operands": []
      },
      "retrieval_plan": {}
    }
  ],
  "direct_response": null
}
```

### Còn Thiếu

- Formula registry mới hỗ trợ một số metric phổ biến.
- Orchestrator chưa chạy entity-by-entity.
- Retrieval đã dùng `entity_plans[].formula_plan` ở mức agent/API để tạo retrieval task theo operand. Solving vẫn chưa dùng trực tiếp `formula_plan`/`evidence_groups`.
- Chưa truyền review issues/missing fields vào entity planning round sau.
- Chưa có `prepared_evidence`/operand grounding theo từng entity.

## 2. Retrieval Chưa Đủ Hybrid Retrieval Như Paper

### Trong Paper

Retrieval kết hợp:

```text
keyword/BM25 retrieval
dense-vector retrieval
table-cell retrieval
graph retrieval
optional cross-encoder reranking
```

### Hiện Tại

Retrieval hiện có:

```text
Neo4j metadata filter
dense-vector cosine similarity
keyword score đơn giản
weighted RRF
```

Chưa có đầy đủ:

- BM25 retrieval thật.
- Table-cell retrieval riêng theo dòng/cột/cell.
- Graph retrieval route độc lập từ natural language sang Cypher.
- Cross-encoder reranking.
- Shared candidate pool từ nhiều retriever.
- Orchestrator full workflow chưa lặp từng row `expansion_outputs` theo `entity_index`.

## 3. Chưa Có Bước RerankCompress Evidence

### Trong Paper

Sau retrieval, hệ thống thực hiện:

```text
E_hat = RerankCompress(E_hat ∪ R_t)
```

Mục tiêu:

- gộp evidence cũ và evidence mới;
- dedupe theo source/content;
- rerank evidence;
- nén context trước khi đưa sang solving/generation;
- tránh context quá dài hoặc nhiễu.

### Hiện Tại

Orchestrator đang lưu evidence và truyền evidence vào Solving theo `evidence_ids`.

Vấn đề:

- nếu `top_k` lớn hoặc bảng dài, solving nhận quá nhiều raw evidence;
- dễ gặp context rot;
- LLM có thể lấy nhầm số liệu trong bảng dài;
- chưa có bước cắt dòng/cell liên quan.

### Hướng Nâng Cấp

Thêm node:

```text
retrieval
-> evidence_preparer
-> solving
```

Base version của `evidence_preparer`:

- nhận `question`;
- nhận `entity_plan`;
- nhận evidence thô;
- chọn evidence chứa operand terms;
- cắt table/text quanh dòng liên quan;
- trả `prepared_evidence` ngắn hơn.

## 4. Chưa Có SolveOrGenerate Đúng Nghĩa

### Trong Paper

Paper dùng bước:

```text
SolveOrGenerate(q, formula_plan, operands, evidence)
```

Nếu có formula được support:

```text
extract operands -> normalize -> calculate bằng code
```

Nếu không có formula support:

```text
generate answer từ evidence
```

### Hiện Tại

Hệ thống hiện có Solving agent cho câu calculate. Với câu search/non-formula, chưa có answer-generation agent riêng.

Hiện search flow chủ yếu:

```text
expansion
-> retrieval
-> reviewer
-> finalize
```

Chưa có agent tạo câu trả lời grounded từ evidence cho intent `search`.

## 5. Reviewer Issues Chưa Điều Khiển Retrieval Round Mạnh

### Trong Paper

Reviewer sinh issue:

```text
missing-evidence
period mismatch
statement-version mismatch
unit mismatch
calculation error
```

Sau đó issues được dùng cho vòng retrieval tiếp theo:

```text
Expand(q, previous_review_issues)
```

### Hiện Tại

Orchestrator có thể loop lại khi:

- Solving trả `needs_data`;
- Reviewer yêu cầu `query_more`;
- Reviewer yêu cầu `rerun_solving`.

Nhưng expansion bổ sung hiện vẫn chủ yếu gọi lại:

```python
expand_query(question)
```

Chưa có input contract chính thức:

```python
expand_query(question, review_findings=..., missing_fields=...)
```

## 6. Operand Grounding Chưa Có Lớp Riêng

### Trong Paper

Mỗi operand nên có:

```text
raw text
normalized value
unit
source
page
period
statement version
```

### Hiện Tại

Solving output có:

```json
{
  "arguments": {},
  "citations": []
}
```

Nhưng chưa có artifact riêng cho:

- extracted operands;
- normalized operands;
- unit conversion;
- source field mapping;
- confidence/validation status từng operand.

## 7. Persistent Terminology Memory Chưa Hoàn Thiện

Database đã có bảng:

```text
feedback_memories
```

Nhưng chưa có lifecycle đầy đủ:

- tạo memory từ review issue;
- approve/reject memory;
- dùng memory để mở rộng query;
- versioning thực tế.

## 8. Graph Hiện Là Structural Index

Neo4j hiện chủ yếu lưu document/section/subsection/chunk và metadata.

Chưa có:

- node cho từng chỉ tiêu tài chính;
- node cho từng value/cell;
- relation theo kỳ/năm;
- relation so sánh cross-period.

## Thứ Tự Ưu Tiên Đề Xuất

Nên nâng cấp tiếp theo thứ tự:

1. Nối orchestrator theo entity-by-entity loop.
2. Nối orchestrator với `retrieve_entity_plan()` theo từng `entity_index`.
3. Thêm `evidence_preparer` để rerank/compress evidence trước Solving.
4. Thêm operand extraction/grounding có normalized value/unit/source.
5. Thêm answer-generation agent cho intent `search`.
6. Reviewer-driven re-expansion/retrieval.
7. Table-cell retrieval riêng.
8. BM25/cross-encoder reranking.
9. Terminology memory lifecycle.
10. Financial-value graph.
