# Bài 10, bổ sung A-2: chi tiết đo mốc tốc độ (29/12/2026, giờ Việt Nam)
Viết SAU khi đã thấy kết quả chính (28/12 23:41), TRƯỚC khi đo. Chỉ mô tả, không đổi tiêu chí nào.
- **Phim:** 30 phim Navarra: 8 phim đã dùng khi chạy thử + 22 phim rút thêm bằng default_rng(20261229) từ các phim còn lại.
- **Sáu cách chạy, cùng mã đã khóa (KHOA_BO.md5):** (1) bản dùng chính, FP16; (2) như 1 nhưng FP32; (3) tích chập 3D gốc FP16; (4) tích chập 3D gốc FP32; (5) như 1, tắt cổng nhánh hộp; (6) như 1, xét cả khối không có phổi.
- Mỗi phim một tiến trình; thứ tự 180 lượt xáo ngẫu nhiên cùng hạt giống; giới hạn 3.600 giây; lượt lỗi ghi lỗi, không chạy lại.
- **Báo:** trung vị thời gian và tỉ số theo cặp cùng phim so với (1), KTC 95% bootstrap theo phim; bộ nhớ GPU; số hộp ≥0,05 khớp.
- Y (YOLO11n) đo sau, trên cùng 30 phim, có mã riêng.
