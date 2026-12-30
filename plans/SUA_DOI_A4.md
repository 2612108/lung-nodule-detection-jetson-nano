# Bài 10, bổ sung A-4: khối lớn hơn có lấy lại độ nhạy đã mất không? (30/12/2026, giờ Việt Nam)
Viết SAU khi đã biết kết quả chính, bậc thang và A-3 (khối 160×160×112 chạy được trên bo, 8/8 phim dưới 10 phút, chậm hơn khoảng 10%), TRƯỚC khi chạy khối lớn trên phim NLST. **Đây là phân tích thăm dò sau khi biết kết quả. Kết luận chính (không đạt biên 3 điểm) giữ nguyên dù kết quả này ra sao.**
- **Chạy:** máy trạm, 492 phim NLST, đúng mã đã khóa (chay10.py, det10.py), lõi 128×128×96, lề 16×16×8, FP16, bỏ khối không có phổi, cổng nhánh hộp, tích chập viết lại. Chỉ một cấu hình, không thử thêm cỡ khối nào khác trên NLST.
- **So sánh (cùng cách chấm, luật vùng phổi, bootstrap 10.000 lần theo người như bac_pt10.py):** độ nhạy ở 1 báo động giả/phim của khối lớn L so với (1) khối nhỏ cùng máy (bac3), (2) cửa sổ lớn R. Báo hiệu và CI 95%, thêm độ nhạy trung bình 1/8–8 và nhóm dưới 6 mm. Không kiểm định, không đặt tiêu chí đạt.
- **Cách viết, định trước:** (a) CI của L − bac3 nằm trên 0: "khối lớn hơn lấy lại một phần độ nhạy"; so với R báo kèm, không nói đạt biên. (b) CI chứa 0: "không cho thấy khối lớn hơn giúp ích", không nói hai cỡ ngang nhau. (c) CI dưới 0: báo kém hơn. Mọi trường hợp: ghi là chạy trên máy trạm, trên bo mới thử 8 phim phát triển, và bộ nhớ trống của bo lúc đó chỉ còn 78–218 MB.
- Nếu có phim lỗi: tính là không có hộp, báo số lỗi. Chạy phân tích một lần.

---
**30/12/2026, 07:40 VN: KHÔNG CHẠY.** Anh Tuyến quyết định chốt bài 10, để phần này cho phản biện hỏi. Chưa có phim NLST nào chạy khối lớn, chưa có kết quả nào. Khóa md5 ở LOCK_A4.md5 là của bản trước ghi chú này (git 56adf61).
