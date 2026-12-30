# Bài 10, sửa đổi A-1: khóa mã, trọng số, cấu hình, ngưỡng và mã phân tích (27/12/2026 10:57, giờ Việt Nam)
Khóa TRƯỚC khi bo hay bản cắt khối chạy bất kỳ phim NLST501 nào.

## 1. Cấu hình được chọn (theo quy tắc mục 6, trên 211 phim Navarra, 130 nốt)
Lõi 96×96×64, chồng 16×16×8, GroupNorm tính trong khối, FP16, PyTorch, bật cả ba cách tăng tốc.
| Cấu hình | FROC | Hiệu so R (KTC 95%) | Độ nhạy @1 |
|---|---|---|---|
| R | 0,515 | – | 0,500 |
| Trong khối, FP32 | 0,514 | −0,001 (−0,016 đến 0,040) | 0,523 |
| Trong khối, FP16 (**chọn**) | 0,514 | −0,001 (−0,016 đến 0,040) | 0,523 |
| Hằng số từ cửa sổ lớn, FP32 | 0,470 | −0,045 (−0,057 đến 0,001) | 0,485 |
Đã thử thêm rồi bỏ: chồng 32×32×16 (dừng ở phim thứ 4, khối tính gấp 1,9 lần nên chậm hơn); lõi 128×128×96 (hết bộ nhớ trên bo); TensorRT (không cần).
Trên bo, FP16 nhanh hơn FP32 (trung vị 278 so với 297 giây, 8 phim).

## 2. Điều kiện "output-preserving" (8 phim Navarra trên bo, FP32)
(a) viết lại tích chập và (b) bỏ nhánh hộp khi không có điểm trên 0,02: 74/74 hộp có điểm ≥0,05 khớp cả hai chiều, lệch điểm 0,0000, vị trí ≤0,0001 mm → ĐẠT. Chỉ nói cho 8 phim này, cùng công thức chứng minh.

## 3. Ngưỡng cố định (1 báo nhầm mỗi phim trên Navarra, đã áp luật vùng phổi)
R: 0,964; J: 0,941 (điểm làm tròn 3 số, lấy từ trên ngưỡng đó; out/nguong.json).

## 4. Chạy chính trên bo
nlst_bo.sh: thứ tự out/thu_tu.txt, mỗi phim một tiến trình, giới hạn 1.800 giây. Thời gian của một phim tính từ lúc mở file DICOM đầu tới khi có hộp cuối và ghi file; nạp mô hình (khoảng 14 giây) báo riêng, kèm phân tích phụ cộng cả thời gian nạp. Phim lỗi hoặc quá 1.800 giây: ghi lỗi, không chạy lại. Mất điện: phim đang dở chạy lại một lần.
Điều kiện bo: cấp xung tối đa GPU 921,6 MHz, CPU 1.479 MHz; có quạt PWM do hệ thống điều khiển; không chạy giao diện đồ họa. Nguồn điện: chưa ghi nhận, sẽ hỏi.

## 5. Đính chính điều đã biết trước (mục 2 của đề cương)
Đề cương ghi độ nhạy đã biết của R là 41–46% "ở 1 báo nhầm mỗi phim". Đúng ra đó là độ nhạy ở **ngưỡng 0,964 cố định từ Navarra**; trên NLST501 ngưỡng đó chỉ cho 0,18 báo nhầm mỗi phim. Khi thử mã gom hôm nay đã thấy số của R và Y trên NLST501: ở đúng 1 báo nhầm mỗi phim, R đạt 64,8% (không luật vùng phổi: 60,9%), Y 52,3–53,2%. Biên −3 điểm và mọi tiêu chí GIỮ NGUYÊN. Nửa bề rộng KTC của R khoảng 3,8 điểm.
Vì ngưỡng cố định cho rất ít báo nhầm trên NLST501, phần "báo nhầm J − R dưới +0,25" của phụ chính 1 dễ đạt; bài phải nói điều này.

## 6. Các việc còn lại sau khi khóa
Bậc thang trên máy trạm (NLST501) có thể tính song song, nhưng không mở cho tới khi hộp của bo đã khóa mã băm. Đo thời gian Y và các mốc tốc độ làm sau lượt chạy chính, có mã riêng.
