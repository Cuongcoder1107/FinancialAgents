# So sánh Reviewer: VietFinDocAgent và dự án hiện tại

> **Baseline lịch sử trước refactor:** implementation được mô tả trong bảng đã
> được gỡ khỏi dự án. Reviewer hiện không được chạy trong các pipeline này; xem
> [agent_reviewer.md](./agent_reviewer.md) để biết trạng thái hiện tại.

| Khía cạnh | Reviewer trong paper **VietFinDocAgent** | Reviewer trước refactor | Mức độ tương đồng |
|---|---|---|---|
| **Mục tiêu** | Kiểm tra câu trả lời/kết quả Solving dựa trên evidence và phát hiện review issues. | Cũng kiểm tra câu trả lời, citations, retrieval scope và kết quả Solving. | **Giống về mục tiêu tổng quát** |
| **Operand và evidence** | Kiểm tra evidence có hỗ trợ các operands cần thiết hay không; ghi nhận operand thiếu hoặc chưa được chứng minh. | Kiểm tra trạng thái Solving, citations của operands và việc citation có thuộc evidence group tương ứng. | **Khá giống**, nhưng chưa tự đối chiếu mọi giá trị với đúng ô trong bảng |
| **Kỳ và phiên bản báo cáo** | Kiểm tra period và statement version để tránh dùng nhầm kỳ hoặc trộn phiên bản báo cáo. | Kiểm tra metadata phạm vi của entity, retrieval và nguồn citation, như năm/kỳ/loại báo cáo. | **Có triển khai**, nhưng chủ yếu dựa trên metadata |
| **Đơn vị** | Kiểm tra tính nhất quán của đơn vị. | Reviewer nhận Solving result và LLM được hướng dẫn kiểm tra units; các kiểm tra xác định tập trung nhiều hơn vào calculator inputs, kết quả và citations. | **Một phần** |
| **Phép tính** | Phát hiện calculation issues/failures và đưa vấn đề vào review feedback. | Có kiểm tra xác định: gọi lại calculator với inputs của Solving, so sánh kết quả, kiểm tra answer giữ nguyên kết quả và citations bao phủ operands. | **Có kiểm tra rõ cho câu calculate** |
| **Cách xử lý lỗi** | Tạo review issues theo nhóm, ví dụ thiếu evidence, sai kỳ/phiên bản, đơn vị hoặc tính toán. | Trả `approved`, `needs_retrieval` hoặc `rejected`, kèm findings; finding có thể chứa search terms. | **Tương tự về feedback**, khác contract |
| **Retrieval bổ sung** | Review issues dẫn hướng lượt Expansion/Retrieval tiếp theo; paper mô tả vòng lặp có giới hạn. | Khi `needs_retrieval` có search terms, pipeline gọi retrieval bổ sung tối đa hai lượt cho entity đó rồi tiếp tục xử lý và review. | **Giống về ý tưởng vòng lặp**, cách điều phối cụ thể khác |
| **Sửa câu trả lời** | Paper mô tả review issues và vòng lặp solve/retrieve/review; không nên hiểu rằng Reviewer nhất thiết tự viết lại answer. | Reviewer không viết lại answer; pipeline tạo answer lại sau retrieval bổ sung. | **Gần với mô tả paper** |
| **Đọc/đối chiếu bảng** | Paper nêu kiểm tra evidence, kỳ, phiên bản, đơn vị và phép tính, nhưng phần mô tả không đặc tả một checker xác định cho từng ô/cột. | Reviewer chưa có kiểm tra xác định để xác nhận mỗi số trong answer thuộc đúng dòng/cột; phần này phụ thuộc vào LLM review. | **Chưa đảm bảo phát hiện nhầm cột** |

## Kết luận của baseline trước refactor

Reviewer trước refactor đã hiện thực hóa một phần khung chức năng paper mô tả.
Tuy nhiên, không nên xem hai hệ thống là tương đương hoàn toàn; đặc biệt,
implementation đó chưa xác minh chắc chắn từng giá trị với đúng ô/cột trong
bảng. Đây là khoảng trống liên quan đến lỗi nhầm cột đã gặp. Implementation cũ
đã được gỡ và nội dung trong bảng chỉ dùng làm baseline thiết kế.

## Nguồn đối chiếu

- Paper: [`papers/KSE_2026_AI4EcoBiz_extracted.txt`](../../papers/KSE_2026_AI4EcoBiz_extracted.txt), mục III-A, III-E và Algorithm 1.
- Trạng thái hiện tại: [agent_reviewer.md](./agent_reviewer.md).
