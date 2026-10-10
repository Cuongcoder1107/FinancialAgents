# Table-First Retrieval Policy

## Mục Tiêu

Khi câu hỏi cần lấy số liệu tài chính hoặc tính toán chỉ số, hệ thống nên ưu tiên `chunk.type = table`.

Lý do: dữ liệu đã parse trong `Test/pipeline/parsing` cho thấy các chỉ tiêu số liệu quan trọng thường nằm trong bảng, ví dụ:

- doanh thu thuần
- lợi nhuận sau thuế
- tổng tài sản
- nợ ngắn hạn
- tiền và tương đương tiền
- thu nhập lãi thuần
- tổng thu nhập hoạt động

Các chunk `text` vẫn quan trọng cho chính sách kế toán, thuyết minh, giải thích, kiểm toán, cam kết và cơ sở lập báo cáo.

## File Policy

Policy nằm ở:

```text
Test/skills/financial_chunk_policy.py
```

Các hàm chính:

```python
should_prefer_table(...)
infer_required_chunk_type(...)
```

## Quy Tắc

Nếu `intent = calculate`:

```json
{
  "required_chunk_type": "table"
}
```

Nếu `intent = search` nhưng câu hỏi/keywords là chỉ tiêu hoặc số liệu tài chính:

```json
{
  "required_chunk_type": "table"
}
```

Nếu `intent = search` và câu hỏi thiên về mô tả/chính sách/thuyết minh:

```json
{
  "required_chunk_type": null
}
```

## Áp Dụng Trong Expansion

Expansion dùng policy khi tạo:

```text
entity_plans[].retrieval_plan.required_chunk_type
```

Vì vậy câu hỏi như:

```text
Tìm doanh thu thuần của AAA năm 2024
```

sẽ tạo retrieval plan ưu tiên `table`.

## Áp Dụng Trong Retrieval

Retrieval cũng áp dụng policy như lớp bảo vệ thứ hai khi chọn chunk từ outline.

Nếu Expansion output cũ không có `required_chunk_type`, Retrieval vẫn tự infer trước khi chọn chunk.

Outline selector hiện nhận tree gọn chỉ gồm section và table metadata:

```cypher
{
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

Vì vậy, với flow hiện tại, outline routing ưu tiên chọn bảng. Full content, unit và page range chỉ được lấy sau khi đã chọn `table.id`.

## Outline Retrieval

Table-first là bộ lọc loại chunk, còn outline là chiến lược chọn chunk. Retrieval hiện dùng outline cho cả câu hỏi search và calculate:

```text
query outline theo metadata tài liệu
-> chọn table phù hợp với plan
-> tải full table chunk
```

Nếu outline không tìm được chunk phù hợp, Retrieval trả `needs_evidence`; hiện không có vector/keyword fallback.
