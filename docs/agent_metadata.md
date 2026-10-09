# Agent Metadata hiện tại

## Vai trò

Metadata chạy ở giai đoạn ingest tài liệu, không phải runtime question answering. Agent trích metadata cấp document từ report text đã parse.

## File chính

- `Test/agents/metadata/agent.py`
- `Test/skills/metadata_extraction_prompt.py`, `Test/skills/web_stock_symbol_resolution_prompt.py`, `Test/skills/table_description_prompt.py`
- `Test/tools/web_search.py`

## API hiện có

```python
extract_metadata(
    report_text: str,
    source_name: str = "",
    *,
    stock_symbol_web_results: list[dict] | None = None,
) -> dict
```

External web search không còn được agent tự gọi trực tiếp trong `extract_metadata()`. Caller có thể truyền `stock_symbol_web_results` nếu muốn LLM resolve ticker từ kết quả Tavily đã chuẩn bị.

## Output contract

```json
{
  "report_type": "hợp nhất | riêng lẻ | null",
  "reporting_period": "Q1 | Q2 | Q3 | Q4 | cả năm | null",
  "report_year": 2025,
  "company_name": "...",
  "stock_symbol": "AAA"
}
```

## Tool layer

`Test/tools/web_search.py` chứa Tavily search tool:

- `search_stock_symbol_candidates()`

Tool này dùng để caller/pipeline lấy web results trước, không phải storage.

## Quy trình hiện tại

1. Khởi tạo metadata null.
2. Duyệt tối đa 4 cửa sổ, mỗi cửa sổ 1.000 ký tự.
3. Gọi LLM extract các field còn thiếu.
4. Validate partial output và merge.
5. Nếu caller truyền web results và còn thiếu ticker, LLM chọn ticker từ web results.
6. Validate object cuối.

## Giới hạn hiện tại

- Table-description flow chưa được nối hoàn chỉnh.
- Chưa có persistence riêng cho ingest metadata trong MySQL session store.
- Không dùng tên file làm evidence để tự suy luận metadata.


