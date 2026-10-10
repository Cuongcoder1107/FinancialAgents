# Operand Evidence Flow

## Mục Tiêu

Với các câu hỏi tính toán, Solving không nên đọc một danh sách evidence chung rồi tự đoán số liệu. Thay vào đó, Retrieval gom evidence theo từng operand của công thức.

Ví dụ ROE:

```text
net_income
beginning_equity
ending_equity
```

Mỗi operand có một nhóm evidence riêng.

## Luồng Hiện Tại

```text
Expansion
-> tạo formula_plan.operands
-> Retrieval
-> tạo evidence_groups theo operand
-> Storage lưu chunks thành evidence
-> Storage gắn evidence_id ngược lại vào evidence_groups
-> Orchestrator đưa operand_evidence_groups vào state
-> Solving nhận evidence + operand_evidence_groups
```

## Response Pipeline

Các endpoint pipeline trả thêm:

```json
{
  "operand_evidence_groups": [
    {
      "entity_index": 0,
      "operand_name": "net_income",
      "query": {},
      "evidence_ids": ["ev-..."]
    }
  ]
}
```

## Persistence

Base hiện tại chưa tạo bảng riêng cho operand evidence. Mapping được lưu trong:

- `agent_runs.output_json` của Retrieval, vì `retrieval_result.evidence_groups` đã được annotate `evidence_ids`.
- Response state của pipeline qua `operand_evidence_groups`.

Nếu sau này cần query/debug trực tiếp bằng SQL, có thể tách bảng riêng:

```text
operand_evidence_mappings
- mapping_id
- session_id
- retrieval_run_id
- entity_index
- operand_name
- evidence_id
- rank_in_group
```

## Tác Dụng

- Giảm nhiễu context cho Solving.
- Biết rõ operand nào thiếu evidence.
- Dễ retry retrieval riêng cho operand bị thiếu.
- Reviewer có thể kiểm tra từng operand/citation rõ hơn.
