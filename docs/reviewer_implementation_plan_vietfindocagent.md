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

## Trạng thái triển khai

Reviewer cũ đã được thay bằng contract deterministic một entity trong
`langgraph_agents/reviewer/`. Giai đoạn 1 và vòng điều phối Giai đoạn 2 đã được
implement trong pipeline `expansion_retrieval_solving`; bước tổng hợp nhiều
entity sau khi review đã được nối trong cùng integration graph. Pipeline
`expansion_retrieval` chưa tích hợp Reviewer.

## Giai đoạn 0 — Chốt phạm vi và tiêu chí nghiệm thu

Giai đoạn này đã được thống nhất trước khi implement:

1. **Phạm vi Reviewer:** mỗi lần Reviewer chạy chỉ nhận và xử lý một entity,
   với scope công ty, năm/kỳ báo cáo và loại báo cáo của entity đó. Reviewer
   không quản lý queue hoặc điều phối nhiều entity.
2. **Phạm vi câu hỏi ban đầu:** hỗ trợ cả entity `search` và `calculate`.
   Nhánh `calculate` nhận kết quả Solving; nhánh `search` nhận draft answer và
   evidence. Cả hai cùng đi qua contract Reviewer một entity.
3. **Luồng đích một entity:**

   ```text
   Expansion(entity)
   -> Retrieval
   -> Solving (nếu calculate) hoặc Generate (nếu search/không có công thức phù hợp)
   -> Reviewer
      ├─ approved -> hoàn tất entity với answer đã kiểm định
      ├─ retry -> bổ sung evidence cho đúng entity rồi chạy lại bước phụ thuộc
      └─ unresolved -> giữ lại issue và không coi draft là answer đã kiểm định
   ```

4. **Quy tắc output:** chỉ `approved` mới là answer được chấp nhận. `retry`
   là quyết định tiếp tục luồng cho cùng entity; `unresolved` giữ lý do dừng.
   Nếu API trả draft để debug, phải tách draft khỏi answer được chấp nhận.
5. **Phân biệt paper và thiết kế dự án:** paper nêu các nhóm issue và vòng
   lặp có giới hạn; schema issue, tên trạng thái, deterministic checks, retry
   policy và giá trị giới hạn lượt là quyết định kỹ thuật của dự án.
6. **Thứ tự mở rộng:** trước tiên implement và kiểm thử trọn luồng cho một
   entity; integration MVP cũng chỉ cần chạy một entity được chọn, không xây
   queue/điều phối nhiều entity. Chỉ mở rộng queue sau khi luồng đơn entity ổn
   định; các kiểm thử tương tác nhiều entity thuộc giai đoạn scale.

**Tiêu chí hoàn tất Giai đoạn 0:** các ràng buộc trên là phạm vi cho các bước
triển khai tiếp theo. Giai đoạn này không thay đổi runtime code.

## Giai đoạn 1 — Reviewer graph độc lập cho một entity

**Trạng thái:** đã implement contract và deterministic review MVP. Graph độc
lập vẫn chỉ kiểm tra một entity; việc gọi lại Expansion/Retrieval được điều
phối ở integration graph, không nằm bên trong Reviewer graph.

Graph mới nằm trong `langgraph_agents/reviewer/` và nhận đúng một entity cùng
retrieval result, draft answer, và solving result nếu intent là `calculate`.
`entity_index` của input, retrieval, draft, solving và entity plan (nếu có)
phải khớp; payload sai schema hoặc trộn entity sẽ raise `ReviewerError`.

Contract output:

```json
{
  "entity_index": 0,
  "decision": "approved",
  "issues": [],
  "review_round": 1,
  "approved_answer": {
    "answer": "...",
    "citations": []
  }
}
```

`review_round` mặc định là 1 và `max_review_rounds` mặc định là 2; cả hai đều
có thể truyền tường minh. Reviewer chỉ trả `approved_answer` (nội dung và
citations) khi quyết định là `approved`. Nếu có issue không retryable thì
quyết định là `unresolved`; chỉ khi tất cả issue đều retryable và còn lượt mới
trả `retry`.

Các kiểm tra deterministic hiện có:

- retrieval có evidence; citation trong draft trỏ tới evidence của đúng lần
  truy xuất; citation metadata không mâu thuẫn metadata evidence;
- company, năm, kỳ và loại báo cáo khớp scope entity; thiếu metadata cần để
  xác minh cũng phát issue;
- calculate có đủ evidence group/citation cho từng operand, citation Solving
  thuộc đúng operand group, và không có operand bắt buộc bị thiếu;
- trạng thái Solving `ambiguous` tạo issue retryable khi mơ hồ gắn với operand
  trong formula plan; mơ hồ ở bước chuẩn hóa `calculator_inputs` là
  calculation issue không retryable;
- đơn vị tài chính nguồn chuyển đổi nhất quán sang calculator inputs; các
  currency khác nhau hoặc result unit lệch formula plan bị từ chối;
- calculator được chạy lại từ inputs đã lưu; kết quả và chuỗi số trong draft
  phải khớp kết quả tính lại.

Đây là deterministic MVP, chưa có LLM semantic review. `approved` chỉ có
nghĩa các kiểm tra đã cấu hình ở trên đều qua; chưa chứng minh nội dung văn
bản search được hỗ trợ ngữ nghĩa, cũng chưa chứng minh operand được đọc đúng
ô/hàng/cột của bảng. Reviewer graph không trực tiếp gọi Expansion/Retrieval
hoặc quản lý queue.

**Kiểm thử:** `test-cases/langgraph_agents/test_reviewer_graph.py` kiểm tra
approved/retry/unresolved, scope/citation, status/round, calculation replay,
unit consistency và ràng buộc đúng một entity.

Các nguyên tắc thiết kế đã áp dụng:

- Không đưa `decompose_claims` / Step 4 vào Reviewer graph hoặc điều kiện
  quyết định có được trả answer hay không. Claim decomposition không thuộc luồng
  Reviewer cốt lõi được mô tả trong paper.
- Contract review dùng các quyết định `approved`, `retry`, hoặc `unresolved`,
  thay cho `passed_step_4` / `rejected`.
- Reviewer dùng contract/validator phù hợp với thiết kế mới, không phụ thuộc
  implementation cũ đã bị xóa.
- Không xóa Solving, Retrieval, Expansion hay answer generation. Đây là các
  vai trò được nối trong vòng lặp integration.

## Giai đoạn 2 — Tích hợp vòng review/retry một entity

**Trạng thái:** đã implement bounded retry loop trong
`langgraph_agents/integration/expansion_retrieval_solving.py`. Pipeline gọi
Reviewer sau Answer Generation; với `calculate`, Solving chạy trước bước này.
Khi Reviewer trả `retry`, feedback được gửi sang Expansion replan cho entity
hiện tại, sau đó Retrieval và Solve/Generate được chạy lại. Evidence được merge
giữa các lượt, giữ các phiên bản xung đột để Reviewer phát hiện thay vì ghi đè.

`max_review_rounds` mặc định là `2`, bao gồm round đầu tiên; builder từ chối
giá trị không phải số nguyên dương. Endpoint
`POST /pipelines/expansion-retrieval-solving` nhận cùng tùy chọn với giới hạn
API `1..5`. Kết quả cuối có `review_status`, `review_results` (review mới nhất
theo entity), `review_history`, `retrieval_history`, `solving_history` và
`draft_answers`. Chỉ answer được approve xuất hiện ở `answers`/`answer`; khi
unresolved, draft không được chấp nhận. Retrieval đã merge evidence giữa các
lượt giữ `status` của tập evidence tích lũy và `latest_retrieval_status` của
lượt Retrieval mới nhất, để trạng thái thất bại/thiếu evidence không bị che
khuất bởi evidence cũ.

**Kiểm thử tích hợp:** có test một entity search retry thành công với feedback
được chuyển vào Expansion và evidence được merge; test calculate approved; và
test hết lượt unresolved không đưa draft vào answer. Multi-entity retry
coordination được kiểm chứng riêng ở Giai đoạn 3; semantic review bằng LLM
vẫn ngoài phạm vi giai đoạn này.

## Giai đoạn 3 — Điều phối nhiều entity và tổng hợp câu trả lời

**Trạng thái:** đã implement trong pipeline
`langgraph_agents/integration/expansion_retrieval_solving.py`.

Queue xử lý từng entity độc lập; retry giữ nguyên cursor ở entity hiện tại và
chỉ thay kế hoạch của entity đó. Khi entity được approved, câu trả lời cùng
citations được giữ trong review state của phiên. Sau khi hoàn tất queue:

- Nếu chỉ có một entity, graph bỏ qua node Aggregate và trả answer đã approved
  cùng citations tương ứng.
- Nếu có nhiều entity và ít nhất một entity được approved, node `aggregate_answers`
  nhận câu hỏi gốc, các answer/citations đã approved và trạng thái/issue của entity
  unresolved, rồi gọi LLM tạo câu trả lời tổng hợp.
- Citation cuối được ghép từ citations của các entity approved; Aggregate không
  thể tạo citation ID mới. Draft của entity unresolved không được đưa vào tập
  câu trả lời được tổng hợp.
- `final_answer_review_status` là `not_reviewed` cho câu do Aggregate tạo,
  nhằm phân biệt việc các answer đầu vào đã được Reviewer duyệt với việc câu
  tổng hợp chưa qua review riêng.
- Nếu tất cả entity unresolved thì không gọi Aggregate và không tạo answer cuối.

**Kiểm thử tích hợp:** có test nhiều entity trong đó AAA được duyệt round đầu,
BBB retry vì thiếu metadata scope rồi được duyệt; xác minh retry chỉ chạy lại
BBB, Aggregate chỉ chạy sau queue, và citations từ cả hai entity được trả ở
`result.citations`.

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

Expansion không còn nhận Reviewer feedback sau khi implementation cũ được gỡ.
Bước này cần định nghĩa và tích hợp lại contract feedback có kiểu rõ ràng;
không thể giả định giao diện cũ vẫn tồn tại.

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

### Bước 6 — Dọn implementation Reviewer cũ (đã hoàn tất)

Reviewer cũ, integration hooks và tests cũ đã được xóa trước khi bắt đầu kế
hoạch này. Sau đó Reviewer mới đã được implement và tích hợp vào pipeline
`expansion_retrieval_solving`; pipeline rút gọn `expansion_retrieval` vẫn trả
`review_status=not_reviewed`. Không lặp lại việc xóa code cũ.

Việc xác minh call sites, API, tests và tài liệu theo contract mới đã được
thực hiện cho pipeline `expansion_retrieval_solving`.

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
| Evidence ID trùng nhưng metadata/content mâu thuẫn | Ghi nhận conflict; không âm thầm ghi đè |
| Max rounds cấu hình sai | Báo lỗi cấu hình trước khi chạy graph |
| Lỗi LLM/tool transient | Chỉ retry theo policy lỗi hạ tầng riêng; không nhầm với review issue |

Trong giai đoạn đơn entity, chạy test unit Reviewer, test graph integration
một entity, test endpoint/error mapping và regression suite liên quan. Kiểm thử
retry giữa nhiều entity được hoãn đến giai đoạn scale.

## Trạng thái và bước tiếp theo

1. Giai đoạn 0–3 đã hoàn tất: review một entity, bounded retry, xử lý queue
   nhiều entity, Aggregate có điều kiện và giữ citations.
2. Test hiện có bao phủ retry search một entity, calculate approved, dừng
   unresolved, retry độc lập trong queue nhiều entity, Aggregate/citations và
   API validation.
3. Semantic review bằng LLM và kiểm chứng ngữ nghĩa claim/evidence vẫn là phần
   mở rộng tương lai, không nằm trong deterministic MVP.

Paper ưu tiên các kiểm tra xác định khi có thể; các mở rộng tiếp theo cần giữ
issue contract và bounded orchestration hiện tại.
