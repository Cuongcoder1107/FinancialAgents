# Retrieval Outline Routing

Retrieval hiện dùng outline cho mọi query intent (`search` và `calculate`), không fallback sang vector/keyword ranking.

```text
entity metadata
-> tìm Document phù hợp trong Neo4j
-> lấy outline gọn ở mức section
-> trong mỗi section chỉ liệt kê các table nếu có
-> chọn table phù hợp với keywords, semantic query và required_chunk_type
-> tải nội dung đầy đủ của table đã chọn theo source_chunk_id
```

## Outline Schema

`query_document_outline()` trả về tree gọn để tránh làm dài context khi sau này đưa cho LLM chọn evidence:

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
      "title": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH",
      "tables": [
        {
          "id": "table-source-chunk-id",
          "table_description": "Bảng báo cáo kết quả hoạt động kinh doanh",
          "type": "table"
        }
      ]
    }
  ]
}
```

Outline không chứa subsection title, text preview, page range, table unit hoặc full text. Các thông tin đầy đủ chỉ được lấy sau khi Retrieval đã chọn `table.id`.

Với câu hỏi tính toán, mỗi operand được chọn riêng và mặc định chỉ chọn một bảng phù hợp nhất. Với câu hỏi tìm kiếm số liệu tài chính, Retrieval vẫn ưu tiên bảng vì outline hiện chỉ expose table metadata.

Nếu outline không chọn được bảng phù hợp, nhóm evidence trả về rỗng và trạng thái `needs_evidence`. Nếu truy vấn outline Neo4j lỗi, Retrieval báo lỗi thay vì âm thầm đổi chiến lược.

Tool liên quan:

- `query_document_outline()` trong `Test/tools/chunk_retrieval.py`.
- `query_entity_chunks_by_source_ids()` trong `Test/tools/chunk_retrieval.py`.
- `Test/export_tree.py` để export đúng outline mà Retrieval đang dùng.
