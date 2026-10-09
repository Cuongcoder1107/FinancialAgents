# Paper Agent Workflow

Tài liệu này mô tả lại các agent/role và luồng xử lý theo bài báo `KSE_2026_AI4EcoBiz.pdf`. Đây là target architecture để đối chiếu và nâng cấp hệ thống hiện tại.

## Mục Tiêu Hệ Thống

VietFinDocAgent là framework multi-agent RAG cho hỏi đáp báo cáo tài chính tiếng Việt. Hệ thống cần xử lý:

- báo cáo dài;
- nhiều bảng;
- nhiều kỳ báo cáo;
- báo cáo hợp nhất/riêng lẻ;
- đơn vị tiền tệ khác nhau;
- số âm trong ngoặc;
- dấu chấm ngăn cách hàng nghìn;
- dấu phẩy thập phân;
- câu hỏi cần tính toán từ nhiều bảng hoặc nhiều phần báo cáo.

Mục tiêu không chỉ là trả lời, mà còn phải trace được:

```text
câu hỏi -> evidence -> operand -> công thức -> kết quả -> review
```

## Các Role Chính Trong Paper

Paper mô tả các role chuyên biệt, được điều phối bởi một stateful controller.

```text
Expansion
Retrieval
Solving
Reviewer
Answer Generator
Calculation Engine
```

Các role này không nhất thiết là conversational agents độc lập. Chúng là các module/agent chuyên trách cùng đọc/ghi shared state.

## Shared State

Các role giao tiếp qua shared state.

State chứa:

```text
question
formula_plan
retrieval_queries
accumulated_evidence
prepared_evidence
extracted_operands
calculation_result
draft_answer
review_issues
final_answer
```

Ý nghĩa:

| Field | Vai trò |
| --- | --- |
| `question` | Câu hỏi gốc của người dùng. |
| `formula_plan` | Kế hoạch công thức và operand cần lấy. |
| `retrieval_queries` | Các query dùng cho retrieval. |
| `accumulated_evidence` | Evidence tích lũy qua nhiều retrieval round. |
| `prepared_evidence` | Evidence đã rerank/compress để đưa vào solving/generation. |
| `extracted_operands` | Các operand đã trích xuất và normalize. |
| `calculation_result` | Kết quả tính toán bằng code. |
| `draft_answer` | Câu trả lời nháp trước review. |
| `review_issues` | Các lỗi/thiếu sót reviewer phát hiện. |
| `final_answer` | Câu trả lời cuối cùng. |

## Expansion Role

### Mục Đích

Expansion chuyển câu hỏi thành kế hoạch truy xuất và tính toán.

Nó không chỉ xác định metadata như công ty/năm/kỳ, mà còn phải xác định:

```text
có cần tính toán không
công thức nào
cần những operand nào
mỗi operand nên tìm bằng từ khóa nào
period/report version nào được yêu cầu
```

### Input

```json
{
  "question": "Tính biên lợi nhuận ròng của AAA năm 2024 trong báo cáo hợp nhất.",
  "previous_review_issues": []
}
```

Ở round đầu:

```text
previous_review_issues = []
```

Ở round sau, reviewer có thể truyền issue:

```json
[
  {
    "category": "missing_evidence",
    "missing_field": "net_revenue",
    "description": "Không tìm thấy doanh thu thuần."
  }
]
```

### Output

Paper mô tả output dạng:

```text
(F_t, O_t, Q_t) = Expand(q, Δ_t-1)
```

Trong đó:

| Thành phần | Ý nghĩa |
| --- | --- |
| `F_t` | Formula candidate. |
| `O_t` | Operand set. |
| `Q_t` | Query set cho retrieval. |
| `Δ_t-1` | Review issues/missing components từ round trước. |

Output JSON gợi ý:

```json
{
  "intent": "calculate",
  "target": {
    "company_code": "AAA",
    "company_name": null,
    "report_year": 2024,
    "reporting_period": "cả năm",
    "report_type": "hợp nhất"
  },
  "formula_plan": {
    "metric": "net_margin",
    "formula": "net_income / net_revenue",
    "result_unit": "%",
    "operands": [
      {
        "name": "net_income",
        "description": "lợi nhuận sau thuế",
        "required": true,
        "search_terms": [
          "lợi nhuận sau thuế",
          "lãi sau thuế",
          "báo cáo kết quả hoạt động kinh doanh"
        ]
      },
      {
        "name": "net_revenue",
        "description": "doanh thu thuần",
        "required": true,
        "search_terms": [
          "doanh thu thuần",
          "doanh thu bán hàng và cung cấp dịch vụ",
          "báo cáo kết quả hoạt động kinh doanh"
        ]
      }
    ]
  },
  "retrieval_queries": [
    {
      "semantic_query": "doanh thu thuần và lợi nhuận sau thuế để tính biên lợi nhuận ròng",
      "keywords": [
        "doanh thu thuần",
        "lợi nhuận sau thuế",
        "báo cáo kết quả hoạt động kinh doanh"
      ]
    }
  ]
}
```

### Vai Trò Trong Multi-Round Loop

Nếu reviewer báo thiếu evidence, Expansion phải sinh query mới dựa trên issue.

Ví dụ:

```text
missing_field = long_term_borrowings
```

Expansion round sau nên bổ sung:

```text
nợ vay dài hạn
vay và nợ thuê tài chính dài hạn
long-term borrowings
```

## Retrieval Role

### Mục Đích

Retrieval lấy candidate evidence từ báo cáo và graph.

Paper mô tả retrieval là hybrid:

```text
keyword/BM25 retrieval
dense-vector retrieval
table-cell retrieval
graph retrieval
```

### Input

```json
{
  "question": "...",
  "target": {
    "company_code": "AAA",
    "report_year": 2024,
    "reporting_period": "cả năm",
    "report_type": "hợp nhất"
  },
  "formula_plan": {...},
  "retrieval_queries": [...]
}
```

### Retrieval Sources

| Retriever | Vai trò |
| --- | --- |
| Keyword/BM25 | Bắt chính xác thuật ngữ kế toán tiếng Việt. |
| Dense-vector | Bắt paraphrase/ngữ nghĩa tương đồng. |
| Table-cell | Tìm dòng/cột/cell chứa line item và value. |
| Graph | Giới hạn đúng company/report/section/period/report version. |

### Output

```json
{
  "evidence_candidates": [
    {
      "evidence_id": "ev-001",
      "content": "<table>...</table>",
      "score": 0.91,
      "source": "AAA_2024_Hopnhat.pdf",
      "page_start": 10,
      "page_end": 11,
      "company_code": "AAA",
      "report_year": 2024,
      "reporting_period": "cả năm",
      "report_type": "hợp nhất",
      "table_cell_metadata": {
        "row_label": "Doanh thu thuần",
        "column_label": "Năm 2024"
      }
    }
  ]
}
```

## RerankCompress Step

### Mục Đích

Paper có bước:

```text
E_hat = RerankCompress(E_hat ∪ R_t)
```

Tức là:

```text
evidence cũ + evidence mới
-> dedupe
-> rerank
-> compress
-> giữ source identifier
```

### Input

```json
{
  "previous_evidence": [...],
  "new_candidates": [...],
  "formula_plan": {...},
  "question": "..."
}
```

### Output

```json
{
  "prepared_evidence": [
    {
      "evidence_id": "ev-001",
      "source_evidence_id": "raw-ev-001",
      "content": "Doanh thu thuần năm 2024: 12.000 tỷ đồng. Lợi nhuận sau thuế năm 2024: 800 tỷ đồng.",
      "covered_operands": [
        "net_revenue",
        "net_income"
      ],
      "source": "AAA_2024_Hopnhat.pdf",
      "page_start": 10,
      "page_end": 11
    }
  ]
}
```

### Lý Do Cần Có

Nếu truyền toàn bộ raw evidence dài sang solving, LLM dễ bị:

```text
context rot
nhầm bảng
nhầm kỳ
nhầm dòng số liệu
```

RerankCompress giúp solving chỉ nhận phần evidence cần thiết.

## Solving Role

### Mục Đích

Solving dùng formula plan, prepared evidence và operand set để trích số liệu cần tính.

Paper yêu cầu numerical answer phải đi qua:

```text
extract operands
normalize values
check units/period/report version
execute formula in code
```

### Input

```json
{
  "question": "...",
  "formula_plan": {
    "metric": "net_margin",
    "formula": "net_income / net_revenue",
    "operands": [...]
  },
  "prepared_evidence": [...]
}
```

### Output

```json
{
  "status": "calculated",
  "metric": "net_margin",
  "operands": [
    {
      "name": "net_income",
      "raw_value": "800 tỷ đồng",
      "normalized_value": 800000000000,
      "unit": "VND",
      "evidence_id": "ev-001",
      "quote": "Lợi nhuận sau thuế năm 2024 là 800 tỷ đồng.",
      "period": "cả năm",
      "report_type": "hợp nhất"
    },
    {
      "name": "net_revenue",
      "raw_value": "12.000 tỷ đồng",
      "normalized_value": 12000000000000,
      "unit": "VND",
      "evidence_id": "ev-001",
      "quote": "Doanh thu thuần năm 2024 là 12.000 tỷ đồng.",
      "period": "cả năm",
      "report_type": "hợp nhất"
    }
  ],
  "calculation_result": {
    "formula": "net_income / net_revenue",
    "result": 6.67,
    "result_unit": "%"
  },
  "draft_answer": "Biên lợi nhuận ròng của AAA năm 2024 là 6,67%."
}
```

Nếu thiếu operand:

```json
{
  "status": "needs_data",
  "missing_operands": [
    "net_revenue"
  ],
  "review_issues": [
    {
      "category": "missing_evidence",
      "field": "net_revenue"
    }
  ]
}
```

## Calculation Engine

### Mục Đích

Calculation Engine thực hiện tính toán bằng code, không để LLM tự làm toán.

Nó xử lý:

- dấu chấm hàng nghìn;
- dấu phẩy thập phân;
- số âm trong ngoặc;
- VND, nghìn VND, triệu VND, tỷ VND;
- đơn vị kết quả `%`, `lần`, `ngày`;
- period và statement version.

### Input

```json
{
  "formula": "net_income / net_revenue",
  "arguments": {
    "net_income": 800000000000,
    "net_revenue": 12000000000000
  }
}
```

### Output

```json
{
  "result": 6.67,
  "result_unit": "%"
}
```

## Answer Generator

### Mục Đích

Nếu câu hỏi không thuộc formula pattern được support, hệ thống không ép tính toán. Thay vào đó, LLM tạo answer từ evidence.

### Input

```json
{
  "question": "...",
  "prepared_evidence": [...]
}
```

### Output

```json
{
  "draft_answer": "...",
  "citations": [
    {
      "evidence_id": "ev-001",
      "quote": "..."
    }
  ]
}
```

Answer Generator vẫn phải bị Reviewer kiểm tra.

## Reviewer Role

### Mục Đích

Reviewer kiểm tra answer/calculation trước khi finalize.

Paper nêu các nhóm lỗi:

```text
missing-evidence
period mismatch
statement-version mismatch
unit mismatch
calculation failure
```

### Input

```json
{
  "question": "...",
  "draft_answer": "...",
  "calculation_result": {...},
  "operands": [...],
  "prepared_evidence": [...]
}
```

### Output

Nếu đạt:

```json
{
  "verdict": "accept",
  "issues": []
}
```

Nếu cần retrieval tiếp:

```json
{
  "verdict": "revise",
  "issues": [
    {
      "category": "missing_evidence",
      "field": "net_revenue",
      "suggested_search_terms": [
        "doanh thu thuần",
        "doanh thu bán hàng và cung cấp dịch vụ"
      ]
    }
  ],
  "next_action": "retrieve_more"
}
```

Nếu sai công thức hoặc sai phép tính:

```json
{
  "verdict": "revise",
  "issues": [
    {
      "category": "calculation",
      "description": "Công thức hoặc argument chưa đúng."
    }
  ],
  "next_action": "rerun_solving"
}
```

## Multi-Round Workflow

Paper biểu diễn workflow như sau:

```text
Require:
  report D
  question q
  graph G_D
  memory m
  top-k
  maximum rounds T

Initialize:
  Δ_0 = empty
  E_hat = empty

For t = 1..T:
  1. (F_t, O_t, Q_t) = Expand(q, Δ_t-1)
  2. R_t = HybridRetrieve(Q_t, D, G_D, k)
  3. E_hat = RerankCompress(E_hat ∪ R_t)
  4. (y_t, trace_t) = SolveOrGenerate(q, F_t, O_t, E_hat)
  5. Δ_t = Review(q, y_t, trace_t, E_hat)
  6. If Δ_t is empty:
       break

Return:
  final answer y_t
  final evidence E_hat
```

## LangGraph Dạng Target

Target workflow có thể map sang LangGraph như sau:

```text
START
-> initialize
-> expand
-> retrieve
-> rerank_compress
-> route_solve_or_generate
   -> solve
   -> generate_answer
-> review
-> route_after_review
   -> finalize
   -> expand/retrieve_more
   -> solve
-> END
```

## Các Artifact Nên Lưu

Theo tinh thần paper, các artifact cần lưu để audit:

| Artifact | Nội dung |
| --- | --- |
| `formula_plan` | Công thức, metric, operands, search terms. |
| `retrieval_candidates` | Candidate evidence từ từng retriever. |
| `prepared_evidence` | Evidence đã rerank/compress. |
| `operands` | Giá trị đã extract/normalize. |
| `calculation_result` | Kết quả code-based calculation. |
| `review_issues` | Các lỗi hoặc thiếu sót reviewer phát hiện. |
| `final_answer` | Câu trả lời cuối cùng. |

## Tóm Tắt Vai Trò

| Role | Input Chính | Output Chính |
| --- | --- | --- |
| Expansion | question, review issues | formula plan, operands, retrieval queries |
| Retrieval | retrieval queries, metadata, graph | evidence candidates |
| RerankCompress | old evidence, new evidence, formula plan | prepared evidence |
| Solving | formula plan, prepared evidence | operands, calculation result, draft answer |
| Calculation Engine | formula, arguments | numeric result |
| Answer Generator | question, prepared evidence | evidence-grounded draft answer |
| Reviewer | draft answer, trace, evidence | accept/revise/block + issues |

## Nguyên Tắc Thiết Kế

- Agent không tự mở database.
- Orchestrator điều phối state và routing.
- Retrieval không trả lời câu hỏi, chỉ trả evidence.
- Solving không tự tìm evidence, chỉ dùng evidence đã chuẩn bị.
- Calculation phải chạy bằng code.
- Reviewer phải kiểm tra period, report type, unit, operand support và arithmetic.
- Evidence phải giữ source/page để audit.
- Multi-round retrieval phải bị giới hạn bởi maximum rounds.
