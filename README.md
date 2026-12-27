# 🎓 Hệ thống Điểm danh Tương tác "Bước tới & Chào Camera"
### *(Interactive Greeting & Active Liveness Face Attendance System)*

> **Học phần:** Thị giác Máy tính (*Computer Vision*) — Giảng viên: **TS. Nguyễn Đức Dũng** (Viện CNTT - VAST)  
> **Tối ưu phần cứng:** Chạy mượt **30+ FPS** thời gian thực trên **Laptop MSI Gaming GF63 Thin** (tự động chọn `CUDA` / `CPU SIMD`, thích ứng sụt FPS `15–30 FPS` trong phòng chiếu tối, giao diện `1280×720` khớp chuẩn máy chiếu HDMI).

---

## 🌟 Điểm nhấn Kỹ thuật & Học thuật

Thay vì gọi một thư viện hộp đen nhận diện bừa mọi người đi ngang qua phía sau, hệ thống xây dựng **chuỗi Pipeline 6 tầng** bám sát toàn bộ giáo trình của TS. Nguyễn Đức Dũng:

1. **Đánh thức Thông minh bằng Trừ nền (`Background Subtraction - MOG2`):** Tự động chuyển sang chế độ nghỉ (`< 3% CPU`) khi không có người trước laptop và bật tức thì khi có chuyển động.
2. **Chống Ngược sáng Phòng học (`YCbCr + CLAHE`):** Tách kênh độ sáng $Y$ khỏi sắc độ $(Cb, Cr)$, cân bằng tương phản cục bộ trên kênh $Y$ giúp giữ nguyên chi tiết khuôn mặt khi đứng ngược đèn/cửa sổ.
3. **Cổng Khoảng cách 3D Lỗ kim (`Pinhole Camera Model`):** Ước lượng khoảng cách thực $Z_c = \frac{f_x \cdot W_{\text{real}}}{w_{\text{px}}}$ (`40 – 145 cm`), tự động phớt lờ sinh viên ngồi xa phía dưới lớp.
4. **Theo vết Đa đối tượng Thích ứng Thời gian $\Delta t$ (`Time-Adaptive SORT`):** Tự cài đặt **Kalman Filter 7 chiều** + **Thuật toán Hungarian** giữ cố định `track_id` ngay cả khi 2 người đi cắt mặt nhau hoặc webcam tự hạ từ `30 FPS` xuống `15 FPS` khi tắt đèn chiếu slide.
5. **Nhận diện Cử chỉ "Vẫy tay Chào" & Chống Giả mạo Chủ động (`YCbCr Skin Mask + Dense Optical Flow`):**
   - Tách mặt nạ da bàn tay vùng hai bên vai–thái dương và giải trường vector dòng quang học $(u, v)$ để bắt dao động ngang đảo chiều của bàn tay vẫy chào.
   - **Chặn đứng điểm danh hộ bằng ảnh điện thoại:** Đối chứng vận tốc bàn tay $\bar{u}_{\text{hand}}(t)$ với vận tốc hộp mặt $\bar{u}_{\text{face}}(t)$ — nếu kẻ gian cầm điện thoại lắc ảnh trước camera (chuyển động cứng toàn khối), hệ thống lập tức báo động đỏ **`SPOOFING BLOCKED`**.
6. **Chọn lọc Khung hình Nét nhất (`Laplacian/Sobel`), Căn chỉnh `5-Point Landmarks` (`112×112`) & Đối sánh `SFace 128-D + FLANN KD-Tree`:**
   - Lọc bỏ ảnh nhòe chuyển động, xoay phẳng mặt nghiêng bằng biến đổi Similarity Affine, gộp vector trung bình trên **Top-3 frames** tốt nhất và tra cứu qua **Brute-Force** hoặc **FLANN** (mở rộng tới **50.000+ nhân sự** trong `< 0.2 ms`), kèm cơ chế **Cooldown** chống ghi trùng tuyệt đối.

---

## 🚀 Hướng dẫn Sử dụng Nhanh trên Laptop MSI Gaming GF63 (Cho Buổi Thu thập Dữ liệu & Demo)

### Bước 1: Tải dự án & Cài đặt 1 chạm
```bash
git clone https://github.com/lebatiep/Attendance.git
cd Attendance
```
* **Trên Windows:** Nháy đúp chạy file **`1_Cai_Dat_Moi_Truong.bat`** *(tự động tạo `.venv`, cài thư viện và kiểm định 3 mô hình `YuNet`, `SFace`, `Haar Cascade` đã đi kèm sẵn trong `models/`)*.
* Hoặc chạy bằng dòng lệnh:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python models/download_models.py
```

---

### Nạp danh sách lớp từ Excel (làm một lần)

File `.xlsx` có dòng tiêu đề gồm **MSV** và **Họ và tên** (hoặc hai cột **Họ đệm**, **Tên**), cột **Lớp** không bắt buộc. Tải file lên ở Web Dashboard, hoặc chạy:

```bash
python enroll_app.py --roster danh_sach_lop.xlsx --class-name "CV-2026"
```

Sinh viên trong danh sách nhưng chưa điểm danh được ghi **VẮNG MẶT** trong báo cáo. Nếu MSV bắt đầu bằng số 0, hãy định dạng cột MSV là *Text*.

### Bước 2: Thu thập Dữ liệu Khuôn mặt các bạn trong lớp (3 Cách Linh hoạt)

* **Cách 1 — Thu thập nối tiếp trực tiếp qua Webcam tại lớp (Nhanh nhất ~5 giây/bạn):**
  Nháy đúp **`2_Thu_Thap_Du_Lieu_Lop.bat`** (hoặc `python enroll_app.py`).
  Webcam giữ mở liên tục; từng bạn ngồi vào cách màn hình ~70 cm, chỉ cần nhập `MSV` (sau khi đã nạp danh sách lớp ở trên) -> hệ thống tự hướng dẫn chụp **5 góc mặt chuẩn** (Thẳng, Nghiêng trái nhẹ, Nghiêng phải nhẹ, Biểu cảm tự nhiên, Khoảng cách chào) và lưu ngay vào SQLite + `data/enrolled_faces/<MSSV>/`.

* **Cách 2 — Thu thập & Quản lý trên Giao diện Web Trình duyệt (`http://localhost:8000`):**
  Nháy đúp **`4_Chay_Web_Dashboard.bat`** (hoặc `python web_app.py`), tải file Excel danh sách lớp lên rồi điền MSV trên form Web để chụp từ Webcam hoặc tải ảnh selfie lên trực tiếp.

* **Cách 3 — Nhập hàng loạt từ thư mục ảnh các bạn gửi qua Zalo / Google Drive:**
  Đặt ảnh từng bạn vào thư mục con `<MSSV>_<Ho Va Ten>/` (hoặc đặt tên file ảnh `<MSSV>_<Ho Va Ten>.jpg`), sau đó chạy:
  ```bash
  python enroll_app.py --import-folder duong_dan_thu_muc_anh --class-name "CV-2026"
  ```

---

### Bước 3: Chạy Kiosk Điểm danh Chính (`1280×720` Chuẩn Máy chiếu HDMI)
Nháy đúp **`3_Chay_Kiosk_Diem_Danh.bat`** hoặc chạy:
```bash
python attendance_app.py
```
*(Nếu muốn chạy thử trên video quay sẵn cảnh cửa lớp đông người hoặc chế độ giả lập không cần webcam: `python attendance_app.py --source duong_dan_video.mp4` hoặc `python attendance_app.py --source synthetic --debug`).*

#### ⌨️ Bảng Phím tắt Tương tác Trực tiếp khi Bảo vệ trước Thầy
| Phím | Chức năng Demo Trực tiếp | Ý nghĩa Học thuật Liên hệ Slide |
| :---: | :--- | :--- |
| **`M`** | Đổi chế độ **`VẪY TAY CHÀO`** $\leftrightarrow$ **`NHÌN THẲNG NHANH`** | Linh hoạt giữa Kiosk chống giả mạo và Cổng công nghiệp giờ cao điểm |
| **`D`** | Bật / Tắt lớp phủ **`DEBUG CV`** | Hiện trực tiếp mặt nạ da `YCbCr`, mũi tên `Optical Flow`, `5 Landmarks` & ảnh `112×112` |
| **`C`** | Bật / Tắt **`YCbCr-CLAHE`** | Demo A/B trực tiếp hiệu quả xử lý ngược sáng phòng học (*Slide Color Spaces*) |
| **`H`** | Đổi nóng **`YuNet (CNN)`** $\leftrightarrow$ **`Haar Cascade`** | So sánh trực tiếp Deep Learning Detector với Viola-Jones (*Slide Object Detection*) |
| **`K`** | Hiệu chuẩn nhanh tiêu cự **`Pinhole`** ở `70 cm` | Căn chỉnh chính xác công thức $Z_c = f_x W / w$ cho mọi webcam (*Slide 3D*) |
| **`R`** | Nạp nóng lại CSDL SQLite & cây `FLANN` | Cập nhật sinh viên mới không cần tắt ứng dụng |
| **`E`** | Xuất ngay Báo cáo **Excel (`.xlsx`) & `.csv`** | Bảng điểm danh tiếng Việt tô màu **CÓ MẶT / VẮNG MẶT** lưu tại `data/exports/` |
| **`Q` / `ESC`** | Thoát an toàn | Đóng luồng camera và worker thread |

---

### Bước 4: Tự động Sinh Đồ thị Báo cáo Khoa học (300 DPI) trên Dữ liệu Thật của Lớp
Sau khi thu thập xong dữ liệu các bạn trong lớp vào `data/enrolled_faces/`, nháy đúp **`5_Chay_Thuc_Nghiem_Bao_Cao.bat`** (hoặc `python benchmarks/run_all_benchmarks.py`). Hệ thống sẽ tự động chạy 4 thí nghiệm trên chính dữ liệu của lớp và cập nhật bảng số liệu tại [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md):

1. **Thực nghiệm 1 — Phát hiện khuôn mặt (`Haar Cascade` vs. `YuNet CNN`):**  
   ![Detector Comparison](benchmarks/plots/1_detector_haar_vs_yunet.png)
2. **Thực nghiệm 2 — `Hand-crafted HOG` vs. `Deep CNN SFace` & Tối ưu Ngưỡng $\theta^*$ trên đường cong ROC / PR:**  
   ![ROC PR Curves](benchmarks/plots/2_roc_pr_hog_vs_cnn.png)
3. **Thực nghiệm 3 — Ablation Study (Ngược sáng + Nghiêng đầu + Nhòe chuyển động):**  
   ![Ablation Study](benchmarks/plots/3_ablation_study.png)
4. **Thực nghiệm 4 — Mở rộng Quy mô Công nghiệp `FLANN KD-Tree` (`50 → 50.000` vectors):**  
   ![FLANN Scalability](benchmarks/plots/4_flann_industrial_scalability.png)

---

## 🗺️ Ánh xạ Giáo trình TS. Nguyễn Đức Dũng $\leftrightarrow$ Cấu trúc Mã nguồn

| Tập Slide Bài giảng | Thuật toán Áp dụng | File Cài đặt |
| :--- | :--- | :--- |
| *Image Formation & Color Spaces* | Không gian màu `YCbCr`, cân bằng sáng `CLAHE`, lọc da tay | [`src/preprocessing.py`](src/preprocessing.py) |
| *Image Object Detection* | `YuNet` Anchor-free CNN, `Viola-Jones Haar Cascade`, `NMS` | [`src/detector.py`](src/detector.py) |
| *3D Reconstruction* | Mô hình `Pinhole Camera` ($Z_c$), tư thế đầu & `5-Point Affine Alignment` | [`src/geometry_3d.py`](src/geometry_3d.py) |
| *Local Features & Matching* | Độ nét `Laplacian / Sobel`, đối sánh `Brute-Force` & `FLANN KD-Tree` | [`src/quality.py`](src/quality.py), [`src/recognizer.py`](src/recognizer.py) |
| *Object Tracking* | `Background Subtraction (MOG2)`, `Time-Adaptive SORT (Kalman + Hungarian)`, `Optical Flow` chống giả mạo | [`src/tracker.py`](src/tracker.py), [`src/greeting_liveness.py`](src/greeting_liveness.py) |
| *Image Recognition & TableSegNet* | `HOG` thủ công vs. `SFace CNN 128-D`, `ROC/PR Curve`, `Ablation Study` | [`src/hog_features.py`](src/hog_features.py), [`benchmarks/run_all_benchmarks.py`](benchmarks/run_all_benchmarks.py) |

* Xem bản kế hoạch kiến trúc & kịch bản thuyết trình 5 phút đầy đủ tại: [`KE_HOACH_DIEM_DANH_CV.md`](KE_HOACH_DIEM_DANH_CV.md).
* Chạy bộ kiểm thử tự động `pytest` (9 bài test đơn vị & tích hợp):
  ```bash
  pytest -v
  ```
