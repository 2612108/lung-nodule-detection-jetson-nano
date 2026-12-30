# Bài 10, bổ sung A-3: khối lớn hơn có chạy được trên bo không (30/12/2026, giờ Việt Nam)
Viết SAU khi đã biết kết quả chính và A-2, TRƯỚC khi chạy. Lý do: phản biện thử 30/12 chỉ ra câu "bộ nhớ buộc phải dùng khối nhỏ" chưa được chứng minh. Khối 160×160×112 mới chỉ thử với bản viết lại 2D và bản mã cũ (hết bộ nhớ ở phim thứ hai); bản 3D gốc dùng ít bộ nhớ hơn.
- **Phim:** 8 phim Navarra đã dùng khi chạy thử (không đụng phim NLST).
- **Hai cách:** lõi 128×128×96, lề 16×16×8, FP16, bỏ khối không có phổi, có cổng nhánh hộp: (a) tích chập 3D gốc; (b) bản viết lại 2D, mã cuối cùng.
- Mỗi phim một tiến trình, giới hạn 3.600 giây, lượt lỗi ghi lỗi, không chạy lại. Nếu (b) hết bộ nhớ ở 2 phim đầu thì dừng (b).
- **Báo:** số phim xong, thời gian, bộ nhớ GPU, bộ nhớ trống, swap. Không đo độ nhạy trên phim kiểm.
- **Viết trong bài:** nếu (a) chạy được trong 10 phút thì phải bỏ câu "bộ nhớ buộc phải dùng khối nhỏ" và nói khối nhỏ là cái giá của tốc độ.
