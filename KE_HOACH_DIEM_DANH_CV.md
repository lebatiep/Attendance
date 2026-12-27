# KẾ HOẠCH CHI TIẾT ĐỒ ÁN THỊ GIÁC MÁY TÍNH
## Đề tài: Hệ thống Điểm danh Tương tác "Bước tới & Chào Camera" (Interactive Greeting Check-in) & Kiến trúc Mở rộng Quy mô Công nghiệp

> **Môn học:** Computer Vision — Giảng viên: TS. Nguyễn Đức Dũng (Viện CNTT - VAST)  
> **Cơ cấu điểm đồ án (40% tổng điểm môn):** 15% Chương trình (Program) + 15% Báo cáo (Report) + 10% Thuyết trình (Presentation)  
> **Thiết bị mục tiêu:** Demo trực tiếp trên Webcam Laptop (chạy mượt $\ge 25\text{–}30\text{ FPS}$ trên CPU, không phụ thuộc GPU NVIDIA/CUDA) + Hỗ trợ luồng Video/RTSP mô phỏng cửa lớp đông người & cổng nhà máy.

---

## MỤC LỤC
1. [Tư duy Thiết kế & Lý do Đề tài Ăn Điểm Tuyệt đối](#1-tư-duy-thiết-kế--lý-do-đề-tài-ăn-điểm-tuyệt-đối)
2. [Ánh xạ 100% Kiến thức từ 8 Tập Slide của Thầy vào Hệ thống](#2-ánh-xạ-100-kiến-thức-từ-8-tập-slide-của-thầy-vào-hệ-thống)
3. [Lựa chọn Công nghệ Tối ưu cho Phần cứng Thực tế & Cấu trúc Thư mục](#3-lựa-chọn-công-nghệ-tối-ưu-cho-phần-cứng-thực-tế--cấu-trúc-thư-mục)
4. [Kiến trúc Pipeline & Toán học Chi tiết Từng Bước](#4-kiến-trúc-pipeline--toán-học-chi-tiết-từng-bước)
5. [Thiết kế Cơ sở Dữ liệu & Máy Trạng thái (State Machine)](#5-thiết-kế-cơ-sở-dữ-liệu--máy-trạng-thái-state-machine)
6. [Phương án Mở rộng cho Lớp Đông Người (50–100 SV) & Công nghiệp (10.000+ Công nhân)](#6-phương-án-mở-rộng-cho-lớp-đông-người-50100-sv--công-nghiệp-10000-công-nhân)
7. [Lộ trình Triển khai Chi tiết 7 Giai đoạn (Từ Số 0 đến Hoàn chỉnh)](#7-lộ-trình-triển-khai-chi-tiết-7-giai-đoạn-từ-số-0-đến-hoàn-chỉnh)
8. [Kế hoạch Thực nghiệm Khoa học (Lấy trọn 15% Điểm Báo cáo)](#8-kế-hoạch-thực-nghiệm-khoa-học-lấy-trọn-15-điểm-báo-cáo)
9. [Đề cương Báo cáo & Kịch bản Demo 5 Phút Trên Bục Giảng](#9-đề-cương-báo-cáo--kịch-bản-demo-5-phút-trên-bục-giảng)

---

## 1. Tư duy Thiết kế & Lý do Đề tài Ăn Điểm Tuyệt đối

Khi dùng webcam laptop làm điểm danh, các đồ án thông thường hay vướng **4 lỗi chí mạng**:
1. **Nhận diện bừa người đi ngang phía sau:** Ai lọt vào góc quay ở bàn dưới cũng bị quét liên tục gây giật lag và báo nhầm.
2. **Dễ bị qua mặt (Spoofing):** Sinh viên ở nhà gửi ảnh chân dung qua Zalo, nhờ bạn trong lớp mở điện thoại giơ trước webcam là điểm danh hộ thành công.
3. **Ghi trùng lặp & Nhấp nháy ID:** Đứng trước camera 3 giây bị ghi vào file điểm danh hàng chục lần; hoặc chỉ hơi nghiêng đầu/ngược sáng là mất nhận diện.
4. **Hộp đen (Black-box):** Chỉ gọi 1 hàm thư viện có sẵn mà không áp dụng các thuật toán nền tảng đã học trên lớp.

### Giải pháp của đồ án này: Mô hình Kiosk "Bước tới & Chào Camera"
Mỗi người khi muốn điểm danh sẽ **bước lại gần laptop (khoảng cách $0.45\text{m} \text{ – } 1.1\text{m}$)** và thực hiện cử chỉ **"Chào Camera"** (vẫy bàn tay hoặc nhìn thẳng/gật đầu tùy chế độ):
* **Chốt chặn không gian (Pinhole Distance Gate):** Chỉ kích hoạt với người đứng trong vùng điểm danh gần camera; tự động phớt lờ toàn bộ người ngồi phía xa.
* **Chốt chặn chủ động & Chống giả mạo (Active Liveness via Greeting):** Kết hợp phân vùng da tay **YCbCr** và dòng quang học **Optical Flow** để bắt chuyển động vẫy tay độc lập với khuôn mặt đứng yên — chặn đứng hành vi giơ ảnh tĩnh hoặc lắc màn hình điện thoại trước camera.
* **Tối ưu hiệu năng bằng Tracking (SORT):** Giữ cố định `track_id` của người đang chào bằng **Kalman Filter + Hungarian Algorithm**, chấm điểm chọn **3 frame nét nhất & thẳng nhất** để chạy mạng CNN nhận diện đúng 1 lần duy nhất rồi khóa Cooldown.

---

## 2. Ánh xạ 100% Kiến thức từ 8 Tập Slide của Thầy vào Hệ thống

Mọi module trong code đều đối chiếu trực tiếp với bài giảng để bảo vệ đồ án thuyết phục nhất:

| Tập Slide của TS. Nguyễn Đức Dũng | Kiến thức Cốt lõi trong Slide | Ứng dụng Trực tiếp trong Code Đồ án |
| :--- | :--- | :--- |
| **1. Course Introduction** | Phân biệt *Image Processing* vs. *Image Analysis*; Cấu trúc chấm điểm 15% Code - 15% Report - 10% Slide | Xây dựng từ mức xử lý ảnh (lọc nhiễu, không gian màu) lên mức phân tích ngữ nghĩa (hành vi chào, danh tính) và đánh giá thực nghiệm chuẩn. |
| **2. Image Formation & Color Spaces** | Sự nhạy sáng của RGB; Tách độ sáng và sắc độ trong **HSV, YCbCr, LAB**; Bài tập **Skin Detection** (tr.16) | 1) Chuyển `BGR -> YCbCr`, áp dụng cân bằng sáng cục bộ **CLAHE** lên kênh $Y$ để chống ngược sáng phòng học.<br>2) Phân ngưỡng kênh $(Cb, Cr)$ tách vùng da bàn tay trong vùng ROI chào camera. |
| **3. Local Features & Object Matching** | Đạo hàm ảnh **Sobel**; Đối sánh đặc trưng **Brute-Force** vs. **FLANN** (*Approximate Nearest Neighbors*) | 1) Dùng đạo hàm Sobel/Laplacian đo độ sắc nét (Sharpness score), loại bỏ frame bị nhòe chuyển động.<br>2) Dùng **Brute-Force** cho lớp nhỏ và **FLANN Index** cho bài toán mở rộng hàng chục ngàn nhân sự. |
| **4. Image Recognition** | *Feature Engineering* (**HOG + SVM/k-NN**) vs. *Feature Learning* (**CNN**); Rủi ro thực nghiệm Vapnik; **Confusion Matrix, Hit Rate, False Alarm Rate, F1, BER, ROC/PR Curve** | 1) Dùng mạng CNN nhẹ (**SFace / MobileFaceNet**) trích xuất vector đặc trưng $x \in \mathbb{R}^{128}$.<br>2) Viết script đối chiếu **HOG + SVM** với **CNN**.<br>3) Vẽ đường **ROC & PR** theo ngưỡng $\theta$ để tối ưu $FP \approx 0$. |
| **5. Object Detection & Segmentation** | **Skin Detection & Region Filtering**; **Viola-Jones (Haar Cascade, Integral Image, AdaBoost)**; **NMS**; **Anchor-free / YOLOv8**; Đánh giá **IoU** | 1) Dùng CNN Detector nhẹ (**YuNet** / **YOLOv8n-face**) + **NMS** phát hiện mặt thời gian thực.<br>2) Viết benchmark so sánh tốc độ & **IoU / Recall** với **Haar Cascade**. |
| **6. Object Tracking** | **Background Subtraction**; **SORT / DeepSORT**; **Kalman Filter** (Motion model); **Hungarian Algorithm**; **Optical Flow** ($\frac{\partial I}{\partial x}u + \frac{\partial I}{\partial y}v + \frac{\partial I}{\partial t} = 0$) | 1) **Background Subtraction (MOG2):** Chế độ nghỉ tiết kiệm CPU khi không có ai trước laptop.<br>2) **Tự cài đặt SORT (Kalman + Hungarian):** Giữ mượt `track_id` khi bước tới.<br>3) **Optical Flow:** Đo vận tốc ngang $u = dx/dt$ phát hiện bàn tay vẫy chào & chống giả mạo. |
| **7. 3D Reconstruction** | **Pinhole Camera Model** ($u = f_x \frac{X_c}{Z_c} + c_x$); **Facial Landmark Detection**; **Pose-invariant Face Recognition** (tr.23–25) | 1) **Pinhole Model:** Ước lượng khoảng cách thực $Z_c$ (cm) từ bề rộng pixel khuôn mặt.<br>2) **5-Point Landmarks:** Ước lượng góc quay đầu (Yaw/Pitch/Roll) và biến đổi Affine xoay phẳng mặt về chuẩn `112x112`. |
| **8. TableSegNet (Nghiên cứu của thầy)** | Tư duy mô hình gọn nhẹ (ít tham số vẫn chính xác), **Ablation Study** (bật/tắt từng thành phần), **Error Analysis** (phân tích ca lỗi) | Tổ chức chương Thực nghiệm trong báo cáo theo đúng chuẩn bài báo *TableSegNet*: có bảng Ablation Study và hình ảnh phân tích các ca nhận diện lỗi. |

---

## 3. Lựa chọn Công nghệ Tối ưu cho Phần cứng Thực tế & Cấu trúc Thư mục

### 3.1. Giải pháp Kỹ thuật Tương thích Mọi Laptop (Zero-CUDA Dependency)
Qua kiểm tra môi trường thực tế trên máy (`Windows`, `Python 3.14`, GPU không dùng NVIDIA CUDA, và mục tiêu mang lên **Laptop** thuyết trình):
* **Không dùng** các thư viện nặng dễ lỗi biên dịch C++ hoặc bắt buộc GPU NVIDIA như `dlib`, `insightface` (bản build Cython) hay `tensorflow-gpu`.
* **Sử dụng lõi `OpenCV DNN` (`opencv-contrib-python`) + `NumPy` + `SciPy` + `Scikit-learn` + `Matplotlib`:**
  * OpenCV tích hợp sẵn module C++ tối ưu SIMD/OpenCL cho `cv2.FaceDetectorYN` (**YuNet ONNX** — chỉ `~230 KB`, chạy **40–60 FPS** trên CPU laptop, trả về luôn Bounding Box + 5 điểm Landmarks) và `cv2.FaceRecognizerSF` (**SFace / MobileFaceNet ONNX** — chỉ `~37 MB`, trích vector `128-D` cực nhanh trong `< 8 ms`).
  * Hỗ trợ nạp thêm `YOLOv8n-face.onnx` qua `cv2.dnn.readNetFromONNX` và `haarcascade_frontalface_default.xml` để làm thực nghiệm so sánh đúng nội dung slide.
  * Tương thích trực tiếp với Python hiện hành và chạy mượt trên mọi laptop Windows chỉ bằng CPU.

### 3.2. Cấu trúc Thư mục Dự án (`c:\Users\c\Desktop\computervision`)

```text
computervision/
├── KE_HOACH_DIEM_DANH_CV.md       # Bản kế hoạch tổng thể (file này)
├── README.md                      # Hướng dẫn cài đặt, hiệu chuẩn và chạy demo
├── requirements.txt               # Danh sách thư viện gọn nhẹ
├── config.yaml                    # Toàn bộ siêu tham số (ngưỡng θ, khoảng cách Z, cooldown, ROI...)
│
├── models/                        # Chứa trọng số mô hình (.onnx, .xml) + script tự động tải
│   ├── download_models.py         # Script tải chính thức YuNet, SFace, Haar Cascade từ OpenCV Zoo
│   ├── face_detection_yunet.onnx
│   ├── face_recognition_sface.onnx
│   └── haarcascade_frontalface_default.xml
│
├── data/
│   ├── attendance.db              # CSDL SQLite (sinh viên, vector đặc trưng, lịch sử điểm danh)
│   ├── enrolled_faces/            # Ảnh gốc & ảnh đã căn chỉnh 112x112 của từng MSSV
│   ├── snapshots/                 # Ảnh chụp khoảnh khắc điểm danh thành công (phục vụ hậu kiểm)
│   ├── exports/                   # File báo cáo điểm danh xuất ra CSV / Excel theo buổi học
│   └── test_videos/               # Video quay thử nghiệm (lớp đông, ngược sáng, giả mạo điện thoại)
│
├── src/
│   ├── __init__.py
│   ├── camera.py                  # Đọc Webcam đa luồng (Threaded Capture) / Đọc Video MP4 / RTSP
│   ├── preprocessing.py           # Chuyển đổi YCbCr, cân bằng sáng CLAHE, Background Subtraction (MOG2)
│   ├── detector.py                # Wrapper thống nhất cho YuNet, YOLOv8n-face (ONNX) và Haar Cascade
│   ├── geometry_3d.py             # Pinhole Distance Estimation (Zc), đánh giá góc Pose & Affine Alignment
│   ├── quality.py                 # Chấm điểm độ nét (Sobel/Laplacian) & chọn Top-K frame tốt nhất
│   ├── tracker.py                 # Tự cài đặt SORT: Kalman Filter + Hungarian Algorithm (IoU + Cosine)
│   ├── greeting_liveness.py       # Phát hiện "Vẫy tay chào" (YCbCr Skin Mask + Optical Flow) & Chống giả mạo
│   ├── recognizer.py              # Trích xuất vector CNN (128D) + Baseline HOG/SVM + Bộ tìm kiếm Brute-Force & FLANN
│   ├── state_machine.py           # Quản lý vòng đời Track: IDLE -> APPROACHING -> GREETING -> VERIFYING -> COOLDOWN
│   ├── database.py                # CRUD SQLite cho Sinh viên, Embeddings và Nhật ký điểm danh
│   └── ui_renderer.py             # Giao diện HUD trực quan trên OpenCV / Giao diện quản lý ( Enrollment & Dashboard)
│
├── benchmarks/                    # Bộ công cụ chạy số liệu & vẽ biểu đồ cho quyển Báo cáo (15% điểm)
│   ├── eval_detection.py          # So sánh Haar Cascade vs. YuNet/YOLOv8 (IoU, Recall, FPS)
│   ├── eval_recognition_roc.py    # So sánh HOG+SVM vs. CNN; Vẽ ROC Curve, PR Curve, chọn ngưỡng θ tối ưu
│   ├── eval_illumination.py       # Ablation Study: Có vs. Không có YCbCr-CLAHE & Face Alignment
│   ├── eval_flann_scale.py        # Benchmark tốc độ Brute-Force vs. FLANN từ 50 đến 50.000 nhân sự
│   └── plots/                     # Thư mục tự động xuất ảnh đồ thị .png chất lượng cao chèn vào Word/LaTeX
│
├── enroll_app.py                  # Chế độ 1: Đăng ký sinh viên mới qua Webcam (chụp 5 góc mặt chuẩn hóa)
└── attendance_app.py              # Chế độ 2: Ứng dụng Điểm danh Chính (Live Webcam Kiosk & Video Batch Mode)
```

---

## 4. Kiến trúc Pipeline & Toán học Chi tiết Từng Bước

### Sơ đồ Luồng Xử lý Thời gian thực

```mermaid
flowchart TD
    A["Webcam Laptop / Video Stream (30 FPS)"] --> B{"Background Subtraction (MOG2)<br/>Có chuyển động > 1.5%?"}
    B -- "Không (Phòng trống)" --> A
    B -- "Có người" --> C["Tiền xử lý Ánh sáng<br/>BGR -> YCbCr + CLAHE kênh Y"]
    C --> D["Face Detection (YuNet / YOLOv8n)<br/>Bounding Box + 5 Facial Landmarks + NMS"]
    D --> E["SORT Multi-Object Tracking<br/>Kalman Filter Predict + Hungarian IoU Match"]
    E --> F{"Kiểm tra Khoảng cách Pinhole<br/>0.45m <= Zc <= 1.15m?"}
    F -- "Ở quá xa (Ngồi dưới lớp)" --> G["Chỉ vẽ khung xám mờ (Bỏ qua)"]
    F -- "Đứng trong vùng Check-in" --> H["Phát hiện Cử chỉ 'Chào Camera' & Liveness<br/>Chế độ A: YCbCr Skin ROI + Optical Flow Vẫy tay<br/>Chế độ B: Nhìn thẳng / Gật đầu ổn định"]
    H --> I["Thu thập Top-3 Frame Chất lượng cao nhất<br/>Độ nét Laplacian + Góc mặt thẳng 5-Landmarks"]
    I -- "Đạt cử chỉ Chào + Đủ 3 Frame tốt" --> J["Face Alignment (Affine 112x112)<br/>+ Trích xuất Vector CNN (128-D L2-norm)"]
    J --> K["Đối sánh Vector (Brute-Force / FLANN)<br/>Cosine Similarity >= Ngưỡng θ"]
    K -- "Khớp >= θ & Chưa Cooldown" --> L["XÁC NHẬN ĐIỂM DANH<br/>Ghi SQLite + Lưu Snapshot + Âm báo + Khóa Cooldown"]
    K -- "Không khớp < θ" --> M["Cảnh báo 'Chưa đăng ký / Thử lại'"]
```

---

### Chi tiết Công thức & Ngưỡng Cài đặt cho Từng Module

#### Bước 0: Đánh thức Camera bằng Background Subtraction (*Slide Object Tracking tr.14*)
* **Cơ chế:** Khi đặt laptop ở bàn giáo viên/cửa lớp lúc chưa có ai đi qua, dùng `cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)` tính mặt nạ tiền cảnh $M_t = |I_t - B_t| > T$.
* **Logic:** Nếu tỷ lệ pixel trắng trên $M_t < 1.5\%$ trong hơn `3 giây`, hệ thống chuyển sang trạng thái `SLEEP` (chỉ kiểm tra chuyển động ở độ phân giải thu nhỏ `160x120`, giảm tải CPU xuống `< 3%`). Ngay khi có người bước vào vùng nhìn, hệ thống bật tức thì lên `30 FPS`.

#### Bước 1: Chuẩn hóa Ánh sáng trong Không gian YCbCr (*Slide Color Spaces tr.10–16*)
* **Cơ chế:** Ánh sáng đèn tuýp hoặc cửa sổ chiếu ngược trong lớp làm giá trị $(R, G, B)$ biến thiên mạnh. Chuyển ảnh sang `YCbCr`:
  $$Y = 0.299R + 0.587G + 0.114B$$
* Chỉ áp dụng **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) lên duy nhất kênh độ sáng $Y$, giữ nguyên 2 kênh sắc độ $Cb, Cr$ rồi gộp lại sang `BGR`. Khuôn mặt bị tối đen do ngược sáng sẽ rõ chi tiết mắt-mũi ngay lập tức mà không bị sai lệch màu da.

#### Bước 2: Phát hiện Mặt & Ước lượng Khoảng cách Pinhole (*Slide 3D Reconstruction tr.8*)
* **Phát hiện:** Bộ `YuNet` xuất ra mỗi khuôn mặt gồm hộp giới hạn $(x, y, w_{\text{px}}, h_{\text{px}})$, điểm tin cậy $c \ge 0.8$ (sau khi lọc **NMS** với $\text{IoU}_{\text{nms}} = 0.4$) và 5 điểm mốc: mắt trái $p_{le}$, mắt phải $p_{re}$, mũi $p_n$, mép trái $p_{lm}$, mép phải $p_{rm}$.
* **Khoảng cách Pinhole:** Từ phương trình chiếu phối cảnh trên slide:
  $$Z_c \approx \frac{f_x \cdot W_{\text{real}}}{w_{\text{px}}}$$
  * Bề rộng khuôn mặt người trưởng thành trung bình $W_{\text{real}} \approx 15.0\text{ cm}$.
  * Với webcam laptop HD tiêu chuẩn (`640x480`), tiêu cự tương đương $f_x \approx 580\text{–}620\text{ px}$ *(có kèm công cụ hiệu chuẩn 1 cú nhấp chuột khi ngồi cách màn hình `60 cm`)*.
  * **Điều kiện vào vùng chào:** $40\text{ cm} \le Z_c \le 115\text{ cm}$ (tương đương $w_{\text{px}} \ge 80\text{ px}$ trên ảnh `640x480`).

#### Bước 3: Theo vết Đa đối tượng SORT (*Slide Object Tracking tr.5–10*)
Tự cài đặt thuật toán **SORT** chuẩn mực (~120 dòng code sạch) để ghi điểm tối đa phần hiểu thuật toán:
1. **Mô hình trạng thái Kalman Filter:** Mỗi `Track` lưu vector trạng thái 7 chiều:
   $$\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^T$$
   trong đó $(u, v)$ là tâm hộp mặt, $s = w \cdot h$ là diện tích, $r = w / h$ là tỉ lệ khung (coi không đổi ngắn hạn), và $(\dot{u}, \dot{v}, \dot{s})$ là vận tốc biến thiên theo mô hình chuyển động đều $\hat{\mathbf{x}}_{t|t-1} = \mathbf{F}\hat{\mathbf{x}}_{t-1|t-1}$.
2. **Ghép cặp bằng Thuật toán Hungarian:** Giữa tập dự đoán $T$ và tập phát hiện mới $D$, lập ma trận chi phí $C_{i,j} = 1 - \text{IoU}(T_i, D_j)$, giải bài toán phân công tối ưu bằng `scipy.optimize.linear_sum_assignment(C)`. Loại bỏ các cặp có $\text{IoU} < 0.3$.
3. **Quản lý vòng đời Track:** Tạo track mới khi xuất hiện liên tiếp `min_hits = 3` frames; xóa track nếu mất dấu quá `max_age = 15` frames (~0.5 giây).

#### Bước 4: Nhận diện Cử chỉ "Chào Camera" & Chống Giả mạo (*Slide Color Spaces tr.16 + Object Tracking tr.11–12*)
Hệ thống hỗ trợ **2 chế độ** (chuyển đổi trực tiếp bằng phím tắt trên giao diện khi demo):

* **Chế độ 1 (Mặc định khi Demo Kiosk): Vẫy tay chào — Active Hand-Wave Liveness**
  1. **Định vị vùng tìm tay (Hand Greeting ROI):** Từ khung mặt $(x, y, w, h)$, xác định 2 ô cửa sổ hai bên vai–thái dương (nơi người dùng tự nhiên giơ bàn tay lên chào):
     * Vùng bên trái & bên phải: rộng $1.3w$, cao $1.6h$, dịch sang hai bên khuôn mặt (loại trừ phần hộp mặt ở giữa).
  2. **Lọc màu da YCbCr (*Skin Segmentation*):** Trong 2 ô ROI, tách mặt nạ nhị phân màu da:
     $$77 \le Cb \le 127 \quad \text{và} \quad 133 \le Cr \le 173$$
     Dùng phép đóng/mở hình thái học (`cv2.morphologyEx` với kernel $5\times 5$) khử nhiễu nền, kiểm tra diện tích vùng da bàn tay đạt tối thiểu $12\%$ diện tích hộp mặt.
  3. **Tính Dòng quang học (Dense Optical Flow - Farnebäck):** Trên vùng ROI qua 2 frame liên tiếp $I_{t-1}, I_t$, giải xấp xỉ trường vector vận tốc $(u, v)$:
     $$\bar{u}_{\text{hand}}(t) = \frac{1}{|\Omega_{\text{skin}}|} \sum_{(p) \in \Omega_{\text{skin}}} u(p, t)$$
  4. **Điều kiện kích hoạt "Vẫy tay hợp lệ" & Chống lắc ảnh điện thoại:**
     * Trong cửa sổ trượt `25 frames` (~0.8 giây), vận tốc ngang của tay $\bar{u}_{\text{hand}}(t)$ vượt ngưỡng chuyển động ($|\bar{u}_{\text{hand}}| > 2.2\text{ px/frame}$) và **đổi dấu ít nhất 2 lần** (vẫy trái $\leftrightarrow$ phải).
     * **Kiểm tra chống giả mạo (Anti-Spoofing Constraint):** Tính đồng thời vận tốc ngang trung bình của vùng khuôn mặt $\bar{u}_{\text{face}}(t)$. Bắt buộc năng lượng dao động của tay phải lớn gấp ít nhất **3 lần** dao động của mặt ($\text{RMS}(\bar{u}_{\text{hand}}) \ge 3.0 \cdot \text{RMS}(\bar{u}_{\text{face}})$ và $\text{RMS}(\bar{u}_{\text{face}}) < 2.5\text{ px/frame}$). Nếu kẻ gian cầm điện thoại lắc qua lắc lại trước camera, cả mặt và tay trên màn hình điện thoại di chuyển cùng một khối cứng $\implies$ bị chặn ngay lập tức với cảnh báo `SPOOFING / RIGID MOTION DETECTED`!

* **Chế độ 2 (Chế độ Nhanh cho Cửa lớp đông / Cổng nhà máy): Bước tới Nhìn thẳng 0.5 giây**
  * Kiểm tra khuôn mặt tiến vào vùng $Z_c \le 1.1\text{m}$, duy trì góc nhìn thẳng trong `12 frames` liên tiếp và có sự biến thiên tự nhiên nhỏ của tỉ lệ khung mặt $\dot{s} > 0$ (người thật bước lại gần làm diện tích mặt phóng to dần trên ảnh theo quy luật phối cảnh 3D).

#### Bước 5: Chấm điểm Chất lượng Frame, Căn chỉnh Affine & Trích xuất Vector CNN (*Slide 3D tr.23–25 & Image Recognition*)
Trong quá trình người đó bước tới và chào, mỗi `track_id` duy trì một hàng đợi tối đa **Top-3 mẫu khuôn mặt chất lượng tốt nhất** theo hàm điểm tổng hợp:
$$Q = 0.45 \cdot S_{\text{sharp}} + 0.40 \cdot S_{\text{frontal}} + 0.15 \cdot S_{\text{size}}$$
* **Độ nét ($S_{\text{sharp}}$):** Phương sai của toán tử Laplacian $\text{Var}(\nabla^2 I_{\text{face}})$ chuẩn hóa. Nếu $\text{Var}(\nabla^2 I_{\text{face}}) < 45.0$ (ảnh nhòe do quay đầu nhanh) $\to$ loại ngay.
* **Độ chính diện ($S_{\text{frontal}}$):** Tính từ 5 điểm mốc Facial Landmarks:
  * Độ lệch ngang (Yaw asymmetry): $\Delta_{\text{yaw}} = \frac{|d(p_{le}, p_n) - d(p_{re}, p_n)|}{d(p_{le}, p_{re})}$. Yêu cầu $\Delta_{\text{yaw}} < 0.28$ (không quay ngang quá ~30 độ).
  * Độ nghiêng đầu (Roll angle): $\alpha = \arctan2(y_{re} - y_{le}, x_{re} - x_{le})$ — sẽ được khử hoàn toàn nhờ phép biến đổi Affine!
* **Căn chỉnh khuôn mặt (5-Point Similarity Transform):** Tìm ma trận biến đổi Affine $M \in \mathbb{R}^{2\times 3}$ bằng bình phương tối tiểu đưa 5 điểm landmark hiện tại khớp về tọa độ chuẩn ArcFace/SFace trên ảnh kích thước `112x112`.
* **Trích xuất & Tổng hợp Đặc trưng:** Đưa 3 ảnh `112x112` tốt nhất qua mạng CNN (`SFace`), thu được 3 vector đơn vị $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3 \in \mathbb{R}^{128}$ ($\|\mathbf{e}_k\|_2 = 1$). Tính vector đại diện trung bình chuẩn hóa:
  $$\bar{\mathbf{e}} = \frac{\sum_{k=1}^3 \mathbf{e}_k}{\left\|\sum_{k=1}^3 \mathbf{e}_k\right\|_2}$$
  *(Lấy trung bình trên Top-3 frames giúp giảm nhiễu ánh sáng tức thời và tăng độ ổn định Cosine Similarity lên rõ rệt so với nhận diện đơn frame).*

#### Bước 6: Đối sánh Danh tính — Brute-Force & FLANN (*Slide Local Features tr.2 & Image Recognition tr.44*)
* **Độ đo tương đồng Cosine & Euclidean chuẩn hóa:** Với các vector đã chuẩn hóa $\|\mathbf{e}\|_2 = 1$:
  $$d_{\text{euclid}}^2(\bar{\mathbf{e}}, \mathbf{e}_{\text{db}}) = \|\bar{\mathbf{e}} - \mathbf{e}_{\text{db}}\|_2^2 = 2 - 2\cos(\bar{\mathbf{e}}, \mathbf{e}_{\text{db}})$$
  Nhờ đẳng thức toán học này, việc tìm cực đại **Cosine Similarity** hoàn toàn tương đương với việc tìm cực tiểu **Khoảng cách Euclidean** trong cây chỉ mục **FLANN KD-Tree** (`cv2.flann_Index` với `algorithm=FLANN_INDEX_KDTREE, trees=4`)!
* **Quyết định theo ngưỡng $\theta$:**
  * Tìm ứng viên gần nhất $i^* = \arg\max_i \cos(\bar{\mathbf{e}}, \mathbf{e}_i)$.
  * Nếu $\cos(\bar{\mathbf{e}}, \mathbf{e}_{i^*}) \ge \theta$ (mặc định với SFace là $\theta \approx 0.38\text{–}0.45$, sẽ được tinh chỉnh chính xác bằng đường cong **ROC** ở Giai đoạn 7): **Xác nhận danh tính!**
  * Ngược lại: Gán nhãn `UNKNOWN` (Người lạ).

---

## 5. Thiết kế Cơ sở Dữ liệu & Máy Trạng thái (State Machine)

### 5.1. Lược đồ Cơ sở Dữ liệu SQLite (`data/attendance.db`)
Thiết kế chuẩn 3 bảng quan hệ để mỗi sinh viên có thể lưu **nhiều vector góc mặt khác nhau** (ví dụ: có đeo kính & không đeo kính):

1. **Bảng `students`:**
   * `student_id` (`TEXT PRIMARY KEY` — VD: `"20230001"`)
   * `full_name` (`TEXT NOT NULL` — VD: `"Nguyen Van A"`)
   * `class_name` (`TEXT` — VD: `"CNTT-K68"`)
   * `avatar_path` (`TEXT`)
   * `created_at` (`DATETIME`)
2. **Bảng `face_embeddings`:**
   * `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
   * `student_id` (`TEXT FOREIGN KEY -> students.student_id`)
   * `pose_tag` (`TEXT` — `"frontal"`, `"left_15"`, `"right_15"`, `"glasses"`)
   * `embedding_blob` (`BLOB` — mảng `float32` 128 chiều lưu nhị phân)
3. **Bảng `attendance_logs`:**
   * `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
   * `session_date` (`TEXT` — `"YYYY-MM-DD"`, phục vụ truy vấn theo buổi học)
   * `student_id` (`TEXT FOREIGN KEY`)
   * `checkin_time` (`DATETIME`)
   * `cosine_score` (`REAL` — điểm tương đồng thực tế đạt được)
   * `distance_cm` (`REAL` — khoảng cách ước lượng lúc điểm danh)
   * `greeting_type` (`TEXT` — `"HAND_WAVE"` hoặc `"DIRECT_GAZE"`)
   * `snapshot_path` (`TEXT` — đường dẫn ảnh chụp bằng chứng)

### 5.2. Máy Trạng thái cho Từng `track_id` (`src/state_machine.py`)

```mermaid
stateDiagram-v2
    [*] --> FAR_IGNORED: Phát hiện mặt ở xa (Zc > 115 cm)
    FAR_IGNORED --> APPROACHING: Bước lại gần (Zc <= 115 cm)
    [*] --> APPROACHING: Xuất hiện ngay trong vùng gần
    APPROACHING --> WAITING_GREETING: Track ổn định >= 3 frames
    WAITING_GREETING --> VERIFYING: Phát hiện Vẫy tay hợp lệ + Đủ >= 2 frames nét
    WAITING_GREETING --> SPOOF_REJECTED: Phát hiện chuyển động cứng toàn khối (Lắc ảnh ĐT)
    SPOOF_REJECTED --> WAITING_GREETING: Sau 1.5s cảnh báo
    VERIFYING --> CONFIRMED_COOLDOWN: Cosine >= θ (Ghi DB + Phát tiếng Ting!)
    VERIFYING --> ALREADY_CHECKED_IN: Cosine >= θ nhưng MSSV đang trong thời gian Cooldown
    VERIFYING --> UNKNOWN_RETRY: Cosine < θ (Cho phép thử lại tối đa 2 lần)
    UNKNOWN_RETRY --> WAITING_GREETING: Thu thập lại frame mới
    CONFIRMED_COOLDOWN --> [*]: Bước ra khỏi khung hình
    ALREADY_CHECKED_IN --> [*]: Bước ra khỏi khung hình
```

* **Quy tắc Cooldown chống ghi trùng:** Mỗi `student_id` sau khi điểm danh thành công sẽ được lưu vào bộ nhớ đệm `cooldown_dict[student_id] = timestamp` (mặc định `600 giây = 10 phút`). Nếu trong 10 phút đó sinh viên quay lại chào lần nữa, giao diện hiện khung xanh lá cây `"Nguyen Van A - Da diem danh luc 07:55 ✔"` ngay lập tức mà không ghi thêm bản ghi rác vào CSDL.

---

## 6. Phương án Mở rộng cho Lớp Đông Người (50–100 SV) & Công nghiệp (10.000+ Công nhân)

Để trả lời xuất sắc câu hỏi phản biện của thầy về khả năng mở rộng quy mô thực tế, hệ thống được tích hợp sẵn **3 cơ chế cấp công nghiệp**:

1. **Tách luồng Bất đồng bộ (Asynchronous Producer–Consumer Pipeline):**
   * **Luồng 1 (Camera I/O Thread):** Đọc frame liên tục từ webcam/RTSP vào buffer vòng kích thước 1 (luôn lấy frame mới nhất, không bao giờ bị trễ hình tồn đọng).
   * **Luồng 2 (Main Vision Thread - 30 FPS):** Chạy YCbCr-CLAHE + YuNet Detection + SORT Tracking + Optical Flow ROI.
   * **Luồng 3 (Recognition & DB Worker Thread):** Chỉ khi một `track_id` hoàn thành cử chỉ chào, gói Top-3 ảnh `112x112` mới được đẩy vào `Queue` sang Luồng 3 để chạy CNN + FLANN + Ghi SQLite/Snapshot. Nhờ vậy giao diện video **không bao giờ khựng dù chỉ 1 mili-giây** ngay cả khi 4–5 người cùng bước vào cửa một lúc.
2. **Chỉ mục Tìm kiếm Xấp xỉ FLANN (*Approximate Nearest Neighbors*):**
   * Trong `src/recognizer.py`, cài đặt song song `matcher_mode = "brute_force"` và `matcher_mode = "flann"` (`KDTreeIndexParams(trees=4)`).
   * Khi số lượng vector trong CSDL $\ge 500$ (hoặc bật chế độ Industrial Mode), hệ thống tự động dựng cây KD-Tree của FLANN, giữ thời gian tìm kiếm danh tính dưới `< 0.5 ms` ngay cả với **50.000 vector công nhân**.
3. **Chế độ Cổng Nhà máy / Hành lang Lớp học (Multi-Person Gate Mode):**
   * Cho phép truyền đường dẫn file video `--source data/test_videos/classroom_entry.mp4` hoặc luồng camera IP `--source rtsp://...`, tự động chuyển sang chế độ **Virtual Gate + Multi-Track Check-in** (xử lý đồng thời 5–15 khuôn mặt đi qua vạch kiểm soát trong cùng khung hình).

---

## 7. Lộ trình Triển khai Chi tiết 7 Giai đoạn (Từ Số 0 đến Hoàn chỉnh)

Mỗi giai đoạn dưới đây được thiết kế độc lập, làm xong bước nào chạy kiểm chứng ngay bước đó:

### Giai đoạn 1: Khởi tạo Môi trường, Tải Mô hình & Tiền xử lý Ánh sáng
* **Công việc:**
  1. Tạo môi trường ảo Python, cài đặt `opencv-contrib-python`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`.
  2. Viết `models/download_models.py` tự động tải `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` và `haarcascade_frontalface_default.xml` (kèm kiểm tra mã băm SHA256/kích thước file).
  3. Viết `src/camera.py` (đọc webcam đa luồng không trễ) và `src/preprocessing.py` (chuyển đổi `BGR <-> YCbCr`, cân bằng sáng `CLAHE` kênh $Y$, và bộ `BackgroundSubtractorMOG2`).
* **Nghiệm thu Giai đoạn 1:** Mở webcam chia đôi màn hình: bên trái ảnh gốc bị tối/ngược sáng, bên phải ảnh sau `YCbCr-CLAHE` sáng rõ, tốc độ đạt `30 FPS`.

### Giai đoạn 2: Phát hiện Khuôn mặt, Khoảng cách Pinhole & Đánh giá Chất lượng Ảnh
* **Công việc:**
  1. Viết `src/detector.py` bọc cả `YuNet` và `HaarCascade` dưới cùng một interface chuẩn `detect(frame) -> List[FaceBox]`.
  2. Viết `src/geometry_3d.py`: hàm tính khoảng cách $Z_c$ (cm) theo mô hình Pinhole, hàm tính độ lệch góc mặt (Yaw/Pitch/Roll) từ 5 điểm Landmarks, và hàm `align_face_5pts(frame, landmarks)` xuất ảnh chuẩn `112x112`.
  3. Viết `src/quality.py`: hàm chấm điểm độ nét Laplacian/Sobel và bộ đệm `TopKFrameBuffer(k=3)` cho từng người.
* **Nghiệm thu Giai đoạn 2:** Đứng trước webcam thấy hiển thị khoảng cách `Zc: 65 cm` thay đổi mượt khi tiến/lùi, góc mặt báo `Frontal / Tilted`, và cửa sổ nhỏ góc màn hình hiện ảnh mặt `112x112` luôn thẳng đứng dù bạn nghiêng đầu 30 độ.

### Giai đoạn 3: Tự Cài đặt Thuật toán Theo vết SORT (Kalman Filter + Hungarian)
* **Công việc:**
  1. Viết lớp `KalmanBoxTracker` trong `src/tracker.py` sử dụng `cv2.KalmanFilter(7, 4)` dự đoán và cập nhật khung bao khuôn mặt.
  2. Viết hàm tính ma trận **IoU** vector hóa trên NumPy và ghép cặp tối ưu bằng thuật toán **Hungarian** (`linear_sum_assignment`).
  3. Tích hợp quản lý vòng đời `track_id` (`min_hits`, `max_age`).
* **Nghiệm thu Giai đoạn 3:** Hai người bước vào trước webcam, đi chéo qua nhau hoặc lấy tay che mặt nửa giây rồi bỏ ra — `ID #1` và `ID #2` vẫn bám đúng từng người, không bị nhảy số ID mới.

### Giai đoạn 4: Bộ Nhận diện Cử chỉ "Vẫy tay Chào" & Chống Giả mạo (Optical Flow + YCbCr Skin)
* **Công việc:**
  1. Viết `src/greeting_liveness.py`: tính 2 hộp ROI hai bên khuôn mặt, lọc mặt nạ màu da trên không gian `YCbCr` + lọc hình thái học.
  2. Cài đặt tính toán **Optical Flow** (`cv2.calcOpticalFlowFarneback`) trên vùng ROI thu nhỏ (resize `0.5x` để chạy chỉ tốn `< 1.5 ms/frame`).
  3. Viết bộ đếm pha đổi chiều vận tốc ngang $\bar{u}_{\text{hand}}(t)$ kèm điều kiện đối chứng vận tốc mặt $\bar{u}_{\text{face}}(t)$ chống lắc ảnh điện thoại.
  4. Bổ sung chế độ thay thế `DIRECT_GAZE` (nhìn thẳng ổn định) chuyển đổi bằng phím `M`.
* **Nghiệm thu Giai đoạn 4:**
  * Bước tới vẫy tay nhẹ $\to$ Thanh tiến trình chào tăng từ `0% -> 100%` trong `< 0.8 giây` và báo `GREETING VERIFIED!`.
  * Mở ảnh chân dung trên điện thoại đưa vào trước webcam và lắc nhẹ $\to$ Hệ thống báo đỏ `SPOOF / RIGID MOTION BLOCKED!`.

### Giai đoạn 5: CSDL SQLite, Công cụ Đăng ký (Enrollment) & Nhận diện CNN + FLANN
* **Công việc:**
  1. Viết `src/database.py` khởi tạo và truy vấn 3 bảng SQLite + hàm xuất bảng điểm danh ra file `.csv` mở trực tiếp bằng Excel (UTF-8-SIG hiển thị chuẩn tiếng Việt có dấu).
  2. Viết `src/recognizer.py` tích hợp `SFace` trích xuất vector `128-D`, hỗ trợ cả 2 bộ tìm kiếm **Brute-Force** và **FLANN KD-Tree**.
  3. Viết ứng dụng `enroll_app.py`: nhập `MSSV` và `Họ tên`, giao diện hướng dẫn người dùng nhìn thẳng, hơi quay trái, hơi quay phải — tự động lọc 5 bức nét nhất, căn chỉnh `112x112`, trích vector lưu vào `attendance.db`.
* **Nghiệm thu Giai đoạn 5:** Đăng ký thử 2–3 người mất khoảng 10 giây/người, kiểm tra DB lưu đủ 5 vector chuẩn hóa mỗi người.

### Giai đoạn 6: Ghép nối Máy Trạng thái & Hoàn thiện Giao diện Kiosk Điểm danh Chính
* **Công việc:**
  1. Viết `src/state_machine.py` kết nối toàn bộ pipeline với cơ chế Worker Thread bất đồng bộ và Cooldown chống ghi trùng.
  2. Viết `src/ui_renderer.py` và `attendance_app.py`:
     * Màn hình chính bên trái: luồng Camera với khung ngắm trực quan, khoảng cách `cm`, thanh trạng thái vẫy tay, hộp ROI dòng quang học (có thể bấm phím `D` bật/tắt chế độ Debug nhìn thấy trực tiếp vector Optical Flow & mặt nạ da YCbCr để giải thích cho thầy khi thuyết trình!).
     * Bảng Dashboard bên phải: thông tin thẻ sinh viên vừa điểm danh (Ảnh đăng ký vs. Ảnh thực tế + Điểm Cosine %), danh sách lịch sử điểm danh trong buổi, bộ đếm tổng sĩ số và FPS thực tế.
     * Phím tắt điều khiển nhanh khi demo: `M` (Đổi chế độ Vẫy tay / Nhìn thẳng), `D` (Bật/Tắt lớp phủ Debug CV: YCbCr Skin + Optical Flow + Landmarks), `C` (Bật/Tắt cân bằng sáng CLAHE để demo trực tiếp sự khác biệt trước mặt thầy!), `E` (Xuất ngay file Excel/CSV).
* **Nghiệm thu Giai đoạn 6:** Chạy liên tục 15 phút ổn định ở `25–30+ FPS`, giao diện sắc nét, bấm các phím tắt Debug hoạt động tức thì, âm thanh `winsound.Beep` báo hiệu rõ ràng khi điểm danh thành công.

### Giai đoạn 7: Thực nghiệm Định lượng, Vẽ Đồ thị ROC/PR & Đóng gói Báo cáo
* **Công việc:**
  1. Chạy 4 script trong thư mục `benchmarks/` để sinh bảng số liệu và biểu đồ `.png` độ phân giải 300 DPI.
  2. Thu thập 4–6 ảnh chụp tình huống lỗi biên (Error Analysis) từ thực tế sử dụng.
  3. Viết `README.md` hướng dẫn chạy từng lệnh và hoàn thiện tài liệu báo cáo + slide bảo vệ.
* **Nghiệm thu Giai đoạn 7:** Có đầy đủ biểu đồ ROC, PR, bảng Ablation Study, bảng Benchmark FLANN 50.000 vector và video demo dự phòng.

---

## 8. Kế hoạch Thực nghiệm Khoa học (Lấy trọn 15% Điểm Báo cáo)

Bám sát phong cách nghiên cứu của thầy Dũng trong slide *Image Recognition (tr.43–45)* và bài báo *TableSegNet (tr.17–21)*, báo cáo sẽ trình bày **4 thực nghiệm định lượng** rõ ràng:

### Thực nghiệm 1: Phát hiện Khuôn mặt — Cổ điển vs. Deep Learning (*Slide Object Detection*)
* **Đối tượng so sánh:** `Viola-Jones (Haar Cascade)` vs. `YuNet (Anchor-free CNN)`.
* **Tập test:** ~100 khung hình trích từ webcam laptop ở 3 điều kiện: (1) Nhìn thẳng đủ sáng, (2) Nghiêng đầu $20^\circ\text{–}40^\circ$ / đeo kính, (3) Ngược sáng / đứng xa.
* **Chỉ số đo:** **Recall (Hit Rate)**, **Precision**, **IoU trung bình**, và **Tốc độ (FPS / ms trên CPU)**.

### Thực nghiệm 2: Trích xuất Đặc trưng & Tối ưu Ngưỡng $\theta$ qua Đường cong ROC / PR (*Slide Image Recognition tr.44*)
* **Đối tượng so sánh:** `Hand-crafted HOG + Linear SVM / Cosine` vs. `Deep CNN Embedding (SFace 128-D)`.
* **Cách đo:** Tạo các cặp ảnh cùng người (*Positive pairs*) và khác người / người lạ (*Negative pairs*). Quét ngưỡng quyết định $\theta \in [0.10, 0.90]$ với bước nhảy $0.01$.
* **Đồ thị & Bảng số liệu xuất ra:**
  * Đường cong **ROC** (*Hit Rate / TPR* theo *False Alarm Rate / FPR*).
  * Đường cong **Precision–Recall** và điểm cực đại **F1-Score**, **Balanced Error Rate (BER)**.
  * Chỉ ra điểm vận hành tối ưu $\theta^*$ đảm bảo **False Alarm Rate = 0%** (tuyệt đối không nhận nhầm người lạ thành sinh viên trong lớp).

### Thực nghiệm 3: Ablation Study — Đóng góp của Từng Thành phần (*Phong cách Slide TableSegNet tr.18*)
Đo sự thay đổi độ tương đồng Cosine và tỉ lệ nhận diện đúng (*Accuracy / F1*) trên tập ảnh thử thách (ngược sáng + hơi nghiêng đầu + đang di chuyển) khi bật/tắt từng khối kỹ thuật:
1. Chỉ dùng CNN thô (Không CLAHE, Không Alignment, Lấy đại 1 frame đầu tiên).
2. `+ YCbCr-CLAHE` (Cải thiện rõ rệt ở các ca ngược sáng).
3. `+ 5-Point Affine Face Alignment` (Cải thiện mạnh khi sinh viên nghiêng đầu).
4. `+ Top-3 Sharpness Frame Aggregation theo SORT Track` (Bản đầy đủ — đạt F1 cao nhất và ổn định nhất).

### Thực nghiệm 4: Khả năng Mở rộng Công nghiệp & Chống Giả mạo (*Slide Local Features & Object Tracking*)
* **Benchmark Tra cứu Quy mô lớn:** Đo thời gian tìm kiếm trung bình (ms) giữa **Brute-Force** và **FLANN (KD-Tree)** khi quy mô CSDL tăng dần: $N \in \{50, 500, 5.000, 20.000, 50.000\}$ vectors. Vẽ đồ thị đường biểu diễn điểm cắt mà FLANN vượt trội hoàn toàn.
* **Kiểm thử Chống Giả mạo (Anti-Spoofing Test):** Thử 20 lượt người thật tới vẫy tay chào vs. 20 lượt giơ ảnh tĩnh / lắc ảnh trên màn hình điện thoại trước webcam $\to$ Báo cáo tỉ lệ chặn giả mạo thành công (**Spoof Rejection Rate**).

---

## 9. Đề cương Báo cáo & Kịch bản Demo 5 Phút Trên Bục Giảng

### 9.1. Cấu trúc Quyển Báo cáo Khoa học (15% Điểm)
* **Chương 1: Giới thiệu Bài toán & Yêu cầu Thực tế** (Bối cảnh điểm danh lớp học/nhà máy, thách thức trên webcam thường, đóng góp của mô hình Kiosk "Tới chào Camera").
* **Chương 2: Cơ sở Lý thuyết** (Tóm tắt ngắn gọn, đúng công thức toán từ slide của thầy: Không gian màu YCbCr, Mô hình Pinhole, CNN Detection & NMS, Kalman Filter + Hungarian trong SORT, Optical Flow, CNN Metric Learning & FLANN).
* **Chương 3: Kiến trúc Hệ thống Đề xuất** (Sơ đồ khối, Máy trạng thái 5 pha, thuật toán bắt cử chỉ vẫy tay chống giả mạo, kiến trúc đa luồng bất đồng bộ).
* **Chương 4: Thực nghiệm & Đánh giá** (Trình bày 4 thực nghiệm ở Mục 8 kèm đồ thị ROC/PR, bảng Ablation Study và mục **Phân tích Lỗi - Error Analysis**).
* **Chương 5: Kết luận & Hướng phát triển** (Ghép camera kép Stereo Vision tính bản đồ độ sâu Disparity Map cho cổng công nghiệp an ninh cao — nối sang *Slide 3D Reconstruction tr.10–19*).

### 9.2. Kịch bản Demo Trực tiếp 5 Phút Trước Thầy Dũng (10% Presentation + 15% Program)
1. **Phút 1 — Đăng ký trực tiếp tại chỗ (Live Enrollment):** Mời 1 bạn bất kỳ trong lớp (hoặc tình nguyện viên chưa có trong DB) lên nhập tên vào `enroll_app.py`, quay nhẹ mặt mất 8 giây là đăng ký xong $\to$ Chứng minh hệ thống dùng **Metric Learning Embedding** không cần train lại mạng!
2. **Phút 2 — Điểm danh "Tới chào Camera" & Bật lớp phủ Debug CV:** Bạn vừa đăng ký bước tới vẫy tay chào $\to$ Hệ thống phát tiếng *"Ting!"* xác nhận trong `< 1 giây`. Sau đó bấm phím **`D` (Debug Mode)** chiếu trực tiếp lên máy chiếu 4 ô kỹ thuật: *Mặt nạ da YCbCr*, *Vector chuyển động Optical Flow của bàn tay*, *5 điểm Landmark + ảnh mặt đã xoay thẳng 112x112*, và *ID của Kalman Tracker*. Thầy nhìn thấy ngay toàn bộ kiến thức thầy dạy đang chạy sống động!
3. **Phút 3 — Thử thách Ngược sáng & Hai người đi chéo nhau:**
   * Lấy đèn flash điện thoại chiếu từ phía sau lưng làm tối mặt, bấm phím **`C`** tắt/bật `YCbCr-CLAHE` để thấy sự khác biệt trực quan.
   * Hai bạn cùng bước vào đi cắt mặt nhau $\to$ `SORT Tracker` giữ vững từng ID và Cooldown không ghi trùng dữ liệu.
4. **Phút 4 — Thử thách Giả mạo bằng Điện thoại (Điểm nhấn ấn tượng nhất):** Lấy điện thoại chụp ảnh bạn vừa đăng ký, đưa sát vào webcam và lắc qua lại giả vờ vẫy $\to$ Hệ thống hiện cảnh báo đỏ **`RIGID MOTION / SPOOFING BLOCKED`** và từ chối điểm danh.
5. **Phút 5 — Mở rộng Quy mô Lớp đông / Công nghiệp:** Chạy luồng video nhiều người đi qua cửa + chiếu biểu đồ ROC và Benchmark FLANN 50.000 nhân sự, bấm phím **`E`** mở ngay file Excel điểm danh vừa xuất có đầy đủ thời gian, khoảng cách và điểm tin cậy.
