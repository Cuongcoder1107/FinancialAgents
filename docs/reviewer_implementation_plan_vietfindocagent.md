# Kế hoạch implement lại Reviewer theo VietFinDocAgent

## Mục tiêu

Xây dựng lại Reviewer theo vai trò trong paper VietFinDocAgent:

```text
Expand(q, review_issues)
-> Retrieve
-> Merge/Rerank/Compress evidence
-> Solve hoặc Generate
-> Review
   ├─ không còn issue -> hoàn tất entity
   ├─ còn issue và còn lượt -> quay lại Expand/Retrieve
   └─ hết lượt hoặc issue không thể khắc phục -> kết thúc entity với trạng thái chưa được xác minh
```

Reviewer là bộ kiểm tra kết quả và phát ra feedback có cấu trúc để điều khiển
lượt xử lý tiếp theo. Reviewer không phải node phân rã answer thành claims.

Paper mô tả các nhóm issue gồm thiếu evidence, sai kỳ, sai phiên bản báo cáo,
đơn vị và tính toán; giới hạn số lượt để tránh vòng lặp không dừng. Paper không
đặc tả chi tiết schema issue, từng thuật toán kiểm tra hay giá trị cụ thể cho
giới hạn lượt. Các chi tiết trong tài liệu này là thiết kế kỹ thuật đề xuất,
không phải trích nguyên văn paper.

Nguồn chính: [`KSE_2026_AI4EcoBiz_extracted.txt`](../../papers/KSE_2026_AI4EcoBiz_extracted.txt),
mục III-A, III-E và Algorithm 1.

## Phạm vi bắt đầu lại

Implementation Reviewer hiện có các node `check_step_1`, `check_step_2`,
`check_step_3`, `decompose_claims` và `finalize` trong
[`reviewer/graph.py`](../langgraph_agents/reviewer/graph.py). Các integration
graph gọi Reviewer sau khi tạo answer, nhưng chưa dùng findings để chạy lại
Expansion/Retrieval cho cùng entity.

Khi bắt đầu triển khai kế hoạch này:

- Bỏ `decompose_claims` / Step 4 khỏi Reviewer graph và khỏi điều kiện quyết
  định có được trả answer hay không. Claim decomposition không thuộc luồng
  Reviewer cốt lõi được mô tả trong paper.
- Thay contract tuần tự `passed_step_4` / `rejected` bằng quyết định review
  phục vụ điều phối: `approved`, `retry`, hoặc `unresolved` (tên cuối cùng có
  thể chuẩn hóa khi implement).
- Không xóa hàng loạt code Step 1–3 trước khi xác định helper/test nào còn
  được dùng. Chuyển những kiểm tra đúng mục tiêu thành validator/helper dùng
  chung; bỏ những node cũ không còn phù hợp sau khi graph mới đã được kiểm thử.
- Không xóa Solving, Retrieval, Expansion hay answer generation. Đây là các
  vai trò mà Reviewer cần điều phối trong vòng lặp.

## Trách nhiệm của Reviewer mới

### Đầu vào

Reviewer nhận dữ liệu của **một entity và một round hiện tại**:

- Câu hỏi gốc và scope entity (công ty, năm, kỳ, báo cáo hợp nhất/riêng lẻ).
- Entity plan / formula plan và operands cần có.
- Evidence tích lũy từ các round, giữ nguyên ID, nguồn, trang, metadata bảng.
- Kết quả Solving (nếu có), bao gồm status, operands, giá trị đã chuẩn hóa,
  đơn vị, citations và lỗi/thiếu dữ liệu.
- Draft answer và citations (nếu có).
- Review issues của round trước (nếu đây không phải round đầu).
- Số round hiện tại và giới hạn round.

### Đầu ra

Reviewer trả một quyết định có cấu trúc, ví dụ:

```json
{
  "decision": "retry",
  "issues": [
    {
      "category": "missing_evidence",
      "code": "missing_operand",
      "message": "Chưa tìm thấy tổng vốn chủ sở hữu đầu kỳ.",
      "operand_name": "beginning_equity",
      "retryable": true,
      "search_hints": [
        "tổng vốn chủ sở hữu đầu kỳ",
        "vốn chủ sở hữu số đầu năm",
        "mã 410 số đầu năm"
      ],
      "evidence_ids": []
    }
  ],
  "round": 1
}
```

Quy ước:

- `approved`: các kiểm tra Reviewer đã cấu hình đều không còn issue chặn.
- `retry`: còn issue có thể khắc phục bằng truy xuất/plan khác và vẫn còn lượt.
- `unresolved`: không thể retry an toàn, hoặc đã đạt giới hạn lượt; giữ lại
  issue cuối để người gọi/API thấy lý do.
- Issue phải có category/code ổn định cho routing và test; `message` chỉ để
  giải thích. Không điều khiển graph bằng cách parse chuỗi message.
- `search_hints` là gợi ý có thể chuyển cho Expansion/Retrieval, không phải
  bằng chứng và không được dùng thay cho kiểm tra.

## Các bước triển khai

### Bước 1 — Chốt contract và trạng thái cho vòng review

**Mục tiêu:** xác định state owner và schema trước khi nối các node.

**Thiết kế:**

- Tạo kiểu `ReviewIssue`, `ReviewerDecision` và state rõ kiểu thay vì gom mọi
  dữ liệu vào một `dict[str, Any]` không phân biệt round.
- Tách `entity_cursor` khỏi `review_round`. Retry cùng entity không được tăng
  con trỏ queue; chỉ khi entity được approved/unresolved mới chuyển entity kế.
- State tối thiểu cần có:
  - `current_entity`, `entity_plan`, `entity_index`
  - `review_round`, `max_review_rounds`
  - `review_issues`, `review_history`
  - `evidence_by_id` hoặc evidence list có dedupe xác định
  - `retrievals`, `solvings`, `generated_answers`
  - `current_decision`, kết quả cuối theo entity
- Quy định quy tắc merge evidence theo ID; không ghi đè âm thầm khi cùng ID
  có nội dung hoặc metadata mâu thuẫn. Ghi nhận conflict để Reviewer xử lý.
- Đặt `max_review_rounds` mặc định nhỏ, hữu hạn và có thể cấu hình qua builder
  hoặc config hiện có; không cho phép giá trị bằng 0/âm.

**Nơi dự kiến sửa:** `reviewer/state.py`, integration state/builder và các kiểu
schema hiện tại.

**Tiêu chí nghiệm thu:**

- Có thể biểu diễn round đầu, retry cùng entity, entity tiếp theo và trạng
  thái dừng do hết lượt mà không nhập nhằng cursor/round.
- Reducer của LangGraph không làm mất history hoặc nhân đôi dữ liệu ngoài ý
  muốn.

### Bước 2 — Định nghĩa issue taxonomy và bộ kiểm tra Reviewer

**Mục tiêu:** phát hiện các vấn đề paper nêu và chuyển thành issue có thể
route được.

**Nhóm issue tối thiểu:**

1. `missing_evidence`: thiếu evidence hoặc thiếu operand.
2. `period_mismatch`: sai năm/kỳ báo cáo.
3. `statement_version_mismatch`: sai báo cáo hợp nhất/riêng lẻ.
4. `unit_mismatch`: đơn vị operands hoặc kết quả không nhất quán.
5. `calculation_failure`: Solving thất bại, inputs không hợp lệ hoặc phép tính
   không tái lập được.

**Kiểm tra nên dùng deterministic trước:**

- Evidence/citation ID có tồn tại trong evidence tích lũy không.
- Evidence của operand có được Retrieval trả về cho đúng operand không.
- Metadata entity/evidence/citation có cùng công ty, năm, kỳ và report type
  không.
- Operand bắt buộc nào thiếu, mơ hồ hoặc chưa có nguồn.
- Đơn vị operand có tương thích với calculator/formula không; không chỉ so
  sánh `result_unit`.
- Nếu Solving thành công, chạy lại calculator từ inputs đã lưu và so sánh kết
  quả. Nêu rõ giới hạn: kiểm tra này không chứng minh inputs đã được đọc từ
  đúng ô bảng.
- Nếu answer nêu kết quả tính, so sánh với chuỗi/kết quả calculator theo quy
  tắc format thống nhất.

Không tạo finding cho trường hợp không liên quan: ví dụ câu `search` không có
formula thì không phát sinh `calculation_failure`. Phân biệt lỗi có thể sửa
bằng retrieval (thiếu operand/evidence) với lỗi không thể sửa bằng retrieval
(formula plan không hợp lệ, calculator không tồn tại).

**Nơi dự kiến sửa:** thay hoặc tái sử dụng logic phù hợp trong
`reviewer/validators.py`; thêm test unit cho từng loại issue.

**Tiêu chí nghiệm thu:**

- Mỗi nhóm có test positive/negative và output category/code ổn định.
- Khi Solving status không phải `calculated` cho plan `calculate`, Reviewer
  phát issue phù hợp thay vì mặc định không có findings.
- Không tuyên bố xác minh đúng ô/cột nếu chưa có cấu trúc evidence đủ để kiểm
  tra ô/cột.

### Bước 3 — Chuyển issue thành feedback có thể hành động

**Mục tiêu:** cho round sau biết cần bổ sung gì mà không làm thay đổi ý định/câu
hỏi gốc.

**Quy tắc:**

- `missing_operand` → tạo hints từ operand description, search terms trong
  formula plan và nhãn/kỳ còn thiếu.
- `period_mismatch` / `statement_version_mismatch` → giữ nguyên scope entity
  gốc, yêu cầu Retrieval lọc lại đúng metadata; không nới scope âm thầm.
- `unit_mismatch` → chỉ retry nếu có thể tìm lại evidence/operand cùng đơn vị;
  nếu không, kết thúc `unresolved`.
- `calculation_failure` → retry chỉ khi issue gắn với operand/evidence có thể
  bổ sung; lỗi calculator/plan không được lặp retrieval vô ích.
- Bao gồm issue trước đó và các evidence ID đã thử để Expansion tránh lặp lại
  truy vấn/nguồn không hiệu quả.

Expansion hiện nhận `review_findings` và `missing_fields`; xem
[`expansion/state.py`](../langgraph_agents/expansion/state.py) và
[`expansion/nodes.py`](../langgraph_agents/expansion/nodes.py). Integration cần
truyền feedback thật từ Reviewer, không chỉ dựa vào khả năng có sẵn của
Expansion.

**Tiêu chí nghiệm thu:**

- Feedback giữ nguyên `entity_index`, công ty, năm, kỳ và loại báo cáo.
- Hints xuất phát từ issue/plan có căn cứ; không bịa thêm operands hoặc số liệu.
- Round mới có thể nhận biết feedback và tạo plan/query nhắm đúng phần còn
  thiếu.

### Bước 4 — Tạo vòng lặp bounded trong integration graph

**Mục tiêu:** triển khai Algorithm 1 ở cấp một entity trước; sau đó mới lồng
vào queue nhiều entity.

**Luồng đề xuất:**

```text
initialize_entity
-> expand_with_feedback
-> retrieve
-> merge_evidence
-> solve_or_generate
-> reviewer
   ├─ approved -> complete_entity
   ├─ retry và round < max_review_rounds -> expand_with_feedback
   └─ otherwise -> mark_unresolved
```

**Quy tắc điều phối:**

- Không tăng `entity_cursor` khi quay lại vì issue; chỉ tăng `review_round`.
- Mỗi retry phải chạy lại các bước phụ thuộc vào evidence mới: Retrieval, rồi
  Solving/Generate, rồi Reviewer. Không chỉ gọi Reviewer lại trên cùng dữ liệu.
- Expansion round nhận câu hỏi gốc + feedback + scope entity hiện tại. Nếu
  Expansion hiện lập plan toàn câu hỏi, integration phải lọc/validate kết quả
  để không xử lý nhầm entity hoặc làm thay đổi scope.
- Merge evidence cũ/mới, dedupe và giữ provenance; không bỏ evidence cũ cần
  cho phép tính cross-table.
- Dừng ngay khi approved. Khi hết lượt, lưu issue cuối và đánh dấu
  `unresolved`; không tiếp tục retry.
- Quyết định xử lý answer chưa được xác minh phải rõ ràng: không đưa nó vào
  danh sách answer đã approved. Nếu API vẫn trả draft để debug, phải tách riêng
  khỏi answer được chấp nhận.

**Nơi dự kiến sửa:** chủ yếu
`integration/expansion_retrieval.py` và
`integration/expansion_retrieval_solving.py`; không đặt retry loop chỉ bên
trong Reviewer graph vì Reviewer cần điều khiển các subgraph Expansion,
Retrieval, Solving/Generate.

**Tiêu chí nghiệm thu:**

- Test chứng minh feedback từ Reviewer thực sự đi vào Expansion round tiếp
  theo.
- Evidence mới được merge và dùng trong lượt Solving/Generate mới.
- Graph dừng khi approved, khi issue không retryable, và khi chạm giới hạn.
- Nhiều entity vẫn xử lý độc lập; retry một entity không làm bỏ qua entity
  khác hoặc trộn evidence.

### Bước 5 — Final output, trace và lỗi

**Mục tiêu:** kết quả của vòng review có thể kiểm toán được.

Output mỗi entity nên có:

- trạng thái cuối (`approved` / `unresolved`);
- answer cuối được chấp nhận, hoặc `null` nếu chưa được xác minh;
- review issues cuối cùng và `review_history` theo round;
- evidence/retrieval/solving theo round, gồm nguồn và citations;
- số round đã chạy và lý do dừng.

Ghi structured events cho: round bắt đầu/kết thúc, feedback Expansion, query
Retrieval, evidence được thêm/bỏ do dedupe/conflict, Solving/Generate output,
review issues, decision và stop reason. Không nuốt lỗi model/tool thành trạng
thái thành công. Phân biệt lỗi hạ tầng với issue nghiệp vụ có thể retry.

**Nơi dự kiến sửa:** integration `finalize`, `run_log.py` nếu cần, response
models/API và các test integration.

**Tiêu chí nghiệm thu:**

- Trace cho phép lần theo issue → feedback → query mới → evidence mới → review
  mới.
- Lỗi không retryable được trả rõ ràng; lỗi retryable không tạo vòng vô hạn.
- Response không đánh đồng answer draft với answer approved.

### Bước 6 — Gỡ luồng Step 1–4 cũ sau khi thay thế

Sau khi graph mới và integration tests đã pass:

- Gỡ node tuyến tính `check_step_1` → `check_step_2` → `check_step_3` →
  `decompose_claims` khỏi graph hoạt động.
- Gỡ prompt/schema/field `claims` và các trạng thái `passed_step_4` nếu không
  còn consumer nào; cập nhật API/tests/docs tương ứng.
- Chuyển logic hữu ích (scope, citations, calculator recompute) thành helper
  được gọi bởi Reviewer mới, tránh copy-paste hoặc bỏ mất regression checks.
- Tìm tất cả call sites/status consumers trước khi xóa hoặc đổi contract.
- Cập nhật `docs/agent_reviewer.md`,
  `docs/langgraph_pipeline_expansion_retrieval_solving.md` và tài liệu paper
  alignment. Các tài liệu hiện tại có thể chưa khớp code; xác nhận lại bằng
  source/tests trước khi sửa.

**Tiêu chí nghiệm thu:**

- Không còn pipeline phụ thuộc `passed_step_4` hoặc gọi LLM decomposition để
  quyết định chấp nhận answer.
- API, tests và docs dùng cùng contract Reviewer mới.
- Không xóa logic dùng chung hoặc làm mất các regression test Step 1–3 có giá
  trị.

## Ma trận test bắt buộc

| Tình huống | Kỳ vọng |
|---|---|
| Tất cả kiểm tra pass ở round đầu | Approved, không chạy thêm retrieval |
| Thiếu một operand nhưng feedback tìm được | Retry cùng entity, merge evidence, solve/review lại |
| Retrieval round hai không bổ sung evidence hữu ích | Dừng theo max rounds, unresolved với issue cuối |
| Sai kỳ hoặc sai statement version | Issue rõ scope; không trộn evidence sai scope vào phép tính |
| Đơn vị operands không tương thích | Không approve; retry chỉ khi có hướng tìm evidence hợp lệ |
| Solving thất bại do thiếu data | Tạo missing-evidence/calculation issue thích hợp |
| Formula plan hoặc calculator không hợp lệ | Unresolved/error rõ ràng, không retry vô hạn |
| Hai entity trong cùng câu hỏi, một entity retry | Entity còn lại vẫn được xử lý đúng, không trộn state |
| Evidence ID trùng nhưng metadata/content mâu thuẫn | Ghi nhận conflict; không âm thầm ghi đè |
| Max rounds cấu hình sai | Báo lỗi cấu hình trước khi chạy graph |
| Lỗi LLM/tool transient | Chỉ retry theo policy lỗi hạ tầng riêng; không nhầm với review issue |

Chạy test unit Reviewer, test graph integration, test endpoint/error mapping và
toàn bộ bộ test LangGraph sau khi đổi contract.

## Thứ tự bắt đầu thực tế

1. Tạo issue schema + state round, kèm unit tests (Bước 1–2).
2. Làm test integration nhỏ cho đúng một entity và một retry thành công (Bước
   3–4); chưa nối nhiều entity cho đến khi loop đơn entity ổn định.
3. Bổ sung giới hạn vòng, stop conditions, unresolved output và tracing.
4. Mở rộng sang queue nhiều entity, chạy regression suite.
5. Sau cùng mới gỡ hẳn Step 1–4 cũ và cập nhật tài liệu/API.

Không nên bắt đầu bằng việc xóa validators hoặc viết một Reviewer LLM tổng
quát. Paper ưu tiên các kiểm tra xác định khi có thể; thiết kế lại nên tập
trung vào issue contract và orchestration loop trước.
