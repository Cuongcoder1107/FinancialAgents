# Luồng LangGraph: Expansion → Retrieval → Solving → Generate Answer

Tài liệu này mô tả trạng thái hiện tại của
`POST /pipelines/expansion-retrieval-solving`. Reviewer cũ đã được gỡ để refactor
theo từng bước, vì vậy câu trả lời của pipeline hiện **chưa qua Reviewer**.
Pipeline không chạy retrieval bổ sung theo review findings.

## Tổng quan

```text
START
  └─ expand
       ├─ không có entity cần xử lý ───────────────────────────> finalize
       └─ tạo work queue
            └─ retrieve_entity (từng entity)
                 ├─ calculate + retrieval thành công ─> solve_entity
                 ├─ search ───────────────────────────> generate_answer
                 └─ retrieval thất bại ───────────────> generate_answer
                                                        |
                                                        ├─ còn entity → retrieve_entity
                                                        └─ hết entity → finalize
```

Mỗi entity trong queue được xử lý lần lượt. Các bước lập kế hoạch cho entity bên
trong Expansion vẫn có thể fan-out thành các nhánh LangGraph.

## Các bước

### 1. Expansion

Expansion phân tích intent và entity (công ty, năm, kỳ và loại báo cáo), phân
giải mã công ty khi cần, rồi lập entity plan. Integration tạo work queue chỉ từ
các plan `search` hoặc `calculate`. Nếu queue rỗng, graph đi thẳng tới `finalize`
và có thể trả `direct_response`.

### 2. Retrieval ban đầu

`retrieve_entity` gọi Retrieval subgraph cho queue item hiện tại. Kết quả được
thêm vào `retrievals`, bao gồm trạng thái, evidence groups và metadata nguồn.
Lỗi `RetrievalError` được ghi nhận cho entity đó; các entity sau vẫn tiếp tục.

Trong pipeline đầy đủ:

- Retrieval thành công cho `calculate` chuyển sang `solve_entity`.
- `search` chuyển sang `generate_answer`.
- Retrieval thất bại chuyển sang `generate_answer` để trả thông báo thiếu dữ liệu,
  không đưa dữ liệu thất bại vào Solving.

### 3. Solving

Solving chỉ chạy cho entity `calculate` có Retrieval thành công. Nó kiểm tra
plan và dữ liệu đầu vào, trích từng operand từ evidence group tương ứng, kiểm tra
schema/giá trị/đơn vị, chuẩn hóa input và gọi calculator Python khi đủ dữ liệu.
Kết quả gồm status, giá trị, inputs và citations. `SolvingError` được lưu thành
solving result `failed`; nó không bị biến thành kết quả tính toán.

### 4. Generate Answer

`generate_answer` nhận câu hỏi, entity, evidence và solving result (nếu có).
LLM tạo câu trả lời cùng các evidence ID được trích dẫn; code kiểm tra schema và
xác nhận citation ID thuộc tập evidence được cung cấp. Với kết quả calculate,
answer phải giữ nguyên chuỗi kết quả đã định dạng từ Solving. Khi không có
evidence hoặc Solving không hoàn tất, Generate Answer trả lời tương ứng thay vì
bịa kết quả.

### 5. Finalize

Finalize gom retrieval, solving và câu trả lời mới nhất theo entity:

- `retrievals`: retrieval results của các entity.
- `solvings`: solving result mới nhất của từng entity calculate.
- `generated_answers`: câu trả lời mới nhất được tạo cho từng entity.
- `answers`: mọi câu trả lời dạng chuỗi được Generate Answer tạo ra; chưa có
  bước Reviewer để phê duyệt hoặc loại bỏ câu trả lời.
- `reviewer_results`: list rỗng trong trạng thái hiện tại.
- `answer`: các phần tử trong `answers` nối bằng newline; nếu không có câu trả
  lời và queue rỗng thì dùng `direct_response`, còn lại là `null`.

Các câu trả lời này chưa được Reviewer xác nhận. Người dùng cần xem evidence,
citations và `trace` phù hợp trước khi dựa vào chúng.

## Gọi API và trace

```http
POST /pipelines/expansion-retrieval-solving
Content-Type: application/json
```

```json
{
  "question": "Tính biên lợi nhuận gộp của AAA năm 2020 theo báo cáo hợp nhất.",
  "include_trace": true
}
```

`include_trace: true` trả thêm cập nhật theo node trong `trace`; response graph
nằm trong `result`. Trace không có bước Reviewer hay retrieval bổ sung.

## Giới hạn hiện tại

- Retrieval tìm evidence nhưng không tự đảm bảo LLM chọn đúng cột trong bảng.
- Generate Answer kiểm tra citation ID tồn tại, nhưng đây không thay thế việc
  kiểm tra nội dung claim hoặc con số với hàng/cột nguồn.
- Pipeline hiện không validate độc lập tính đúng đắn của câu trả lời sau khi
  Generate Answer kết thúc.
- Reviewer và review-driven retrieval sẽ được đưa trở lại từng bước sau khi từng
  chức năng mới được triển khai và kiểm thử.
