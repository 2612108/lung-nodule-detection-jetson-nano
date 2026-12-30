# Bài 10: đọc trọn một ca CT phổi 3D trên Jetson Nano. ĐỀ CƯƠNG KHÓA (27/12/2026, giờ Việt Nam)
Anh Tuyến giao và cho khóa ngày 27/12/2026. Bản nháp 1 đã được Fable 5.2 phản biện độc lập (revision/phan_bien_de_cuong_1.md: 3/5, chưa nên khóa); bản này đã sửa theo các điểm bắt buộc.

**Tên tạm:** Whole-scan three-dimensional lung nodule detection on a 4-GB embedded board: an output-preserving rewrite of 3D convolution, and accuracy and time against a workstation reference

## 1. Câu hỏi
Giữ nguyên trọng số của một máy dò nốt phổi 3D công khai, chạy **trọn ca CT từ file DICOM** trên bo Jetson Nano 4 GB, không mạng: (1) độ nhạy có giữ được so với máy trạm không; (2) có kịp nhịp một máy chụp tầm soát không?
**Đóng góp kỹ thuật chính:** viết tích chập 3D 3×3×3 thành một tích chập 2D trên ba lát kề nhau, các lát là một lô. Đẳng thức này chứng minh được bằng công thức; mã sẽ công khai.
**Vì sao chọn Nano:** đây là mốc sàn về giá và bộ nhớ; chạy được ở đây thì bo đời sau dễ hơn. Không khẳng định cho bo khác.
Mới tìm tài liệu sơ bộ (Semantic Scholar và web, 27/12/2026). Bài báo chỉ được viết "we did not find" sau khi ghi đủ cơ sở dữ liệu, từ khóa, ngày tìm; không viết "first".

## 2. Điều đã biết trước khi khóa (khai thật)
- Kết quả của máy dò trên NLST501 **ở máy trạm** đã thấy trong hai nghiên cứu trước của nhóm: ở 1 báo nhầm mỗi phim, độ nhạy khoảng 41–46% tùy vùng phổi. Hộp của bản máy trạm đã khóa mã băm từ 24/12/2026 (LOCK_BOXES_NLST.md5) và dùng nguyên.
- Đã biết trên NLST501 có báo nhầm ngoài phổi (vật thử đặt cạnh người). Vì vậy luật "hộp phải nằm trong vùng phổi" được đặt **sau** khi thấy điều này; áp y hệt cho mọi nhánh, và báo R cả khi có lẫn không có luật.
- **Chưa có kết quả nào** của bản cắt khối hay bản chạy trên bo ở NLST501.
- Chạy thử trên bo (chỉ phim Navarra):
  - 8 phim (rút ngẫu nhiên, 284–511 lát), lõi 96×96×64, FP16: đều xong; thời gian từ DICOM tới kết quả trung vị 278 giây (230–329); bộ nhớ GPU cao nhất khoảng 0,8 GB, nhưng RAM trống có lúc chỉ còn 80 MB; GPU nóng dần tới 72,5°C, chưa thấy giảm xung.
  - Lõi 128×128×96: hết bộ nhớ ở phim thứ hai.
  - Độ khớp: trong 24 hộp của R có điểm ≥0,5, bản cắt khối giữ 21 ở mức ≥0,5; điểm trung bình giảm từ 0,85 xuống 0,76. Nghi do GroupNorm tính thống kê trong khối nhỏ. Vì vậy **có khả năng thật là tiêu chí 1 không đạt**; mục 6 cho phép sửa cách tính này trên Navarra.
  - Phép viết lại tích chập, đo riêng: khối 256 kênh 24×24×32 từ 0,47 s xuống 0,14 s, lệch ≤0,0015 (FP16) và ≤0,00003 (FP32). TensorRT với tích chập 3D bị hệ thống ngắt do quá thời gian; với tích chập 2D thì chạy được.

## 3. Thiết bị và điều kiện đo
- **Bo:** Jetson Nano Developer Kit 4 GB (P3448-0000), L4T 32.7.6, CUDA 10.2, PyTorch 1.10, thẻ nhớ microSD 128 GB, swap 2 GB, 4 CPU tối đa 1.479 MHz, GPU tối đa 921,6 MHz (bằng mức MAXN), để hệ thống tự chỉnh xung. Tản nhiệt và nguồn điện ghi rõ trước khi chạy chính.
- **Máy trạm:** Xeon W-2235, RTX 5060 Ti 16 GB.
- Trên bo không chạy việc nào khác. Phim chạy liền nhau theo thứ tự ngẫu nhiên (default_rng(20261227)).

## 4. Các nhánh
- **R, chuẩn:** MONAI lung_nodule_ct_detection 0.6.11 (RetinaNet 3D, ResNet-50, học trên LUNA16), cửa sổ 512×512×192, máy trạm, hộp đã khóa.
- **J, chính:** cùng trọng số, trọn quy trình trên bo: đọc DICOM → tìm phổi → đưa về 0,703×0,703×1,25 mm → cắt khối chồng nhau, chỉ lấy phần lõi mỗi khối → mạng → gộp hộp → ghi file.
- **S, mạng gọn:** cùng kiến trúc nhưng FPN và hai nhánh còn 64 kênh, 2 lớp; học trên LIDC-IDRI ở máy trạm, 3 hạt giống; chạy trên bo.
- **Y, 2D theo lát:** YOLO11n học trên LIDC-IDRI, 3 hạt giống đầu của mô hình đã có; hộp trên NLST501 đã tính ở máy trạm trong nghiên cứu trước (đã thấy kết quả); trên bo chỉ đo thời gian và kiểm trùng hộp ở 30 phim.
- **Bậc thang trên máy trạm, mỗi bậc đổi một thứ:** R → + khối nhỏ (FP32) → + chỉ xét khối có phổi → + FP16 → J trên bo.
- **Mốc tốc độ trên bo (30 phim Navarra):** 3D nguyên bản FP32 và FP16; bản nhanh; bản nhanh bỏ lần lượt từng cách tăng tốc.

**Ba cách tăng tốc và điều được phép nói:** (a) viết lại tích chập: cùng phép tính, chỉ khác sai số làm tròn; (b) nhánh hộp chỉ chạy ở mức có điểm phân loại trên 0,02 trong lõi: cùng danh sách hộp vì dưới 0,02 vốn bị bỏ; (c) bỏ khối không có phổi: **có thể** mất hộp ngoài vùng phổi. Kiểm trên phim phát triển: số hộp khớp, lệch điểm lớn nhất, số hộp mất. (a) và (b) phải khớp 100% hộp có điểm ≥0,05 ở FP32, lệch điểm ≤0,001; không đạt thì không được viết "output-preserving".

## 5. Dữ liệu
- **Phát triển:** chỉ **Navarra** (211 phim; máy dò không học trên bộ này). Không dùng LIDC để chọn cấu hình vì LUNA16 là một phần của LIDC.
- **Kiểm chính:** NLST501, 492 phim của 492 người. Nốt chuẩn: ≥2 bác sĩ và ≥3 mm, 1.612 nốt ở 457 phim. Phim được ghi lại thành chuỗi DICOM (mỗi lát một file) để bo đọc như file từ máy chụp. Học S trên LIDC-IDRI, không trùng người với NLST.

## 6. Chọn cấu hình (trước khi mở NLST501)
Được chọn trên Navarra: cỡ lõi, độ chồng, cách tính thống kê của GroupNorm (trong khối, hay hằng số lấy từ cửa sổ lớn), bộ chạy (PyTorch hay TensorRT). Quy tắc: trong các cấu hình có điểm trung bình FROC giảm không quá 1 điểm phần trăm so với R, lấy cấu hình nhanh nhất; không có cấu hình nào đạt thì lấy cấu hình chính xác nhất. Sau đó khóa mã, trọng số, cấu hình và ngưỡng bằng mã băm (sửa đổi A-1).

## 7. Tiêu chí chính (cả hai phải đạt; α một phía 0,025 cho mỗi tiêu chí)
1. **Độ chính xác.** Độ nhạy ở 1 báo nhầm mỗi phim, J trừ R, cả hai đã áp luật vùng phổi. KTC 95% bằng bootstrap phân vị 10.000 lần theo người, **mỗi lần tính lại ngưỡng của từng nhánh**. Đạt nếu cận dưới trên **−3 điểm phần trăm**.
   *Lý do của −3:* tương đương khoảng 48 trong 1.612 nốt, tức chừng một nốt trên mười phim; nhỏ hơn nửa bề rộng KTC 95% của chính độ nhạy R (khoảng 4–5 điểm). Đây là lựa chọn của nhóm, không phải ngưỡng lâm sàng đã được công nhận.
2. **Thời gian.** Từ lúc mở file DICOM đầu tiên tới lúc ghi xong kết quả, không tính một lần nạp mô hình khi bật máy (báo riêng). Đạt nếu cận dưới Wilson 95% của tỉ lệ phim xong trong **10 phút** đạt từ 95%; với 492 phim, tối đa 15 phim quá giờ hoặc lỗi.
   *Lý do của 10 phút:* giả định một máy chụp nhận một người mỗi 10 phút, bo phải đọc xong trước ca sau. Số phim xong trong 5 phút là phụ. Vì phim chạy liền nhau có thể phụ thuộc nhau do nóng máy, báo thêm thời gian theo thứ tự chạy.

**Luật tính:** trúng khi tâm hộp cách tâm nốt không quá max(bán kính, 5 mm); phân tích độ nhạy dùng luật chặt hơn (trong bán kính). Hộp trúng dấu của một bác sĩ hoặc nốt chuẩn đã có hộp khác trúng: bỏ qua, không tính là báo nhầm. Mọi hộp còn lại là báo nhầm.
**Phim lỗi** hoặc hết bộ nhớ: không tìm thấy nốt nào, không báo nhầm, không đúng giờ. Mất điện hoặc treo bo: chạy tiếp từ phim kế; phim đang dở được chạy lại một lần và ghi rõ; không chạy lại phim đã báo lỗi.
**Sức mạnh:** nếu 6% nốt đổi trạng thái giữa hai nhánh và hiệu thật bằng 0, nửa bề rộng KTC khoảng 1,5 điểm, nên biên −3 kiểm được; hiệu thật xấu hơn khoảng −1,5 thì khó đạt.

## 8. Phụ
**Phụ chính, theo thứ tự (chỉ xét tiếp nếu bước trước đạt):**
1. Ngưỡng cố định: mỗi nhánh dùng ngưỡng đạt 1 báo nhầm mỗi phim trên Navarra. Độ nhạy J − R (cận dưới trên −3) **và** số báo nhầm mỗi phim J − R (cận trên dưới +0,25).
2. J so với Y (trung bình 3 hạt giống): độ nhạy ở 1 báo nhầm mỗi phim, KTC trên 0 thì J hơn; kèm thời gian mỗi phim. Nếu Y ngang J mà nhanh hơn, bài phải nói rõ 3D trên bo không đáng.

**Mô tả, không trị số p:** điểm trung bình FROC (1/8–8); theo cỡ <6, 6–10, >10 mm (đường kính trung vị của các bác sĩ); nốt ung thư (nhãn 1); từng bậc của bậc thang; S so với J và R (khác cả dữ liệu học nên chỉ mô tả); thời gian từng bước; bộ nhớ cao nhất; nhiệt độ; giảm xung. **Điện năng** mỗi phim chỉ báo nếu đọc được cảm biến INA3221 của bo: tổng và phần trừ lúc nghỉ, 30 phim.

## 9. Trình tự
Khóa đề cương → chọn cấu hình trên Navarra → huấn luyện S khi GPU bài 29 xong → khóa A-1 (mã, trọng số, cấu hình, ngưỡng, mã phân tích đã thử trên dữ liệu giả) → chạy NLST501 trên bo **một lần** → khóa hộp → phân tích **một lần**. Kết quả xấu vẫn viết. Tóm tắt của bài phải nêu cả hai tiêu chí chính, kể cả khi không đạt.
Công khai khi nộp: mã, danh sách phim, hộp, thời gian từng phim.

## 10. Hạn chế biết trước
Một loại bo đã cũ; một máy dò gốc có độ nhạy vừa phải; nhãn là dấu bác sĩ; NLST501 giàu ung thư, chỉ 35 phim không có nốt chuẩn; DICOM được tạo lại từ bản lưu; không có bác sĩ dùng thử; NLST501 đã dùng ở các bài khác của nhóm.

## 11. Tạp chí
Journal of Real-Time Image Processing (Springer); dự phòng Medical Engineering & Physics. Hướng dẫn tác giả đọc khi trang Springer mở lại.
