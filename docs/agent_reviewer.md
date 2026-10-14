# Reviewer LangGraph

## Trạng thái hiện tại

Implementation Reviewer cũ đã được gỡ để bắt đầu refactor theo từng bước. Hiện
tại không có Reviewer graph, validator hay node nào được gọi từ các pipeline
LangGraph trong thư mục `langgraph_agents`.

Hai pipeline tích hợp vẫn chạy Expansion, Retrieval, Solving (nếu phù hợp) và
Generate Answer. Sau khi Generate Answer hoàn tất, pipeline trả câu trả lời mà
không kiểm định hoặc lọc theo quyết định Reviewer. Trường `reviewer_results`
trong response hiện là list rỗng để thể hiện chưa có kết quả review. Pipeline
cũng không tự chạy retrieval bổ sung.

## Phạm vi sẽ xây lại

Reviewer sẽ được triển khai lại tuần tự theo từng bước đã thống nhất. Sau mỗi
bước, chỉ chức năng đã hoàn thành mới được nối vào pipeline; bước tiếp theo chỉ
bắt đầu sau khi bước hiện tại đã được kiểm thử. Cho đến khi bước đầu tiên được
triển khai, câu trả lời pipeline cần được xem là **chưa qua Reviewer**.

Tài liệu này sẽ được cập nhật cùng từng bước triển khai để mô tả chính xác input,
output, các kiểm tra và cách điều phối đang hoạt động; hiện không mô tả lại
implementation cũ như chức năng khả dụng.

## Tài liệu lịch sử

[reviewer_comparison_vietfindocagent.md](./reviewer_comparison_vietfindocagent.md)
là bảng đối chiếu implementation trước khi bắt đầu refactor với paper
VietFinDocAgent. Nội dung đó chỉ là baseline lịch sử, không phản ánh trạng thái
Reviewer đang chạy hiện tại.
