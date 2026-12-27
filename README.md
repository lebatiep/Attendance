# Hệ thống Điểm danh Khuôn mặt Tương tác "Bước tới & Chào Camera"
### *Interactive Greeting & Active Liveness Face Attendance System (100% Offline Desktop & USTH ERP Web Portal)*

Hệ thống điểm danh sinh trắc học thời gian thực kết hợp **Kiosk Tương tác Desktop (`1280×720` chuẩn máy chiếu HDMI)** và **Cổng Quản trị Web chuẩn giao diện ERP USTH**, vận hành **hoàn toàn Offline 100%** trên máy cục bộ (không phụ thuộc Internet, CDN, đám mây hay mạng LAN/Wi-Fi).

Thay vì sử dụng một thư viện nhận diện hộp đen quét bừa mọi người đi ngang qua phía sau và dễ bị điểm danh hộ bằng ảnh điện thoại, hệ thống xây dựng **chuỗi Pipeline Thị giác Máy tính 6 tầng** đạt tốc độ **30–70+ FPS trên CPU laptop** (tối ưu cho **MSI Gaming GF63 Thin**), tích hợp **chống giả mạo chủ động bằng dòng quang học (Active Hand-Wave Optical Flow Anti-Spoofing)**, **thu thập khuôn mặt 5 hướng có mũi tên dẫn hướng**, và **quản lý danh sách lớp đồng bộ hai chiều với Excel (`.xlsx`)**.

---

## Mục lục
1. [Kiến trúc Hệ thống Tổng thể](#1-kiến-trúc-hệ-thống-tổng-thể)
2. [Chi tiết Pipeline Thị giác Máy tính 6 Tầng](#2-chi-tiết-pipeline-thị-giác-máy-tính-6-tầng)
3. [Các Công nghệ, Mô hình AI, Thuật toán & Nguồn Trích dẫn](#3-các-công-nghệ-mô-hình-ai-thuật-toán--nguồn-trích-dẫn)
4. [Cấu trúc Thư mục Dự án](#4-cấu-trúc-thư-mục-dự-án)
5. [Hướng dẫn Cài đặt & Sử dụng](#5-hướng-dẫn-cài-đặt--sử-dụng)
6. [Thực nghiệm Định lượng & Kiểm thử Tự động](#6-thực-nghiệm-định-lượng--kiểm-thử-tự-động)

---

## 1. Kiến trúc Hệ thống Tổng thể

Hệ thống được thiết kế theo kiến trúc **3 tầng tách luồng bất đồng bộ (*Asynchronous Producer–Consumer Architecture*)**, trong đó cả ứng dụng **Desktop Kiosk** và **Web Dashboard Offline** đều dùng chung một nhân xử lý duy nhất (`AttendancePipelineEngine` và `AttendanceDatabase`).

### 1.1. Sơ đồ Kiến trúc Đa tầng & Luồng Dữ liệu

```mermaid
flowchart TD
    subgraph IO["TẦNG 1: THU NHẬN & GIAO DIỆN TƯƠNG TÁC (100% OFFLINE)"]
        CAM["ThreadedCamera (CAP_DSHOW / Video / Synthetic)<br/>Đệm khung hình mới nhất 0ms trễ + Đo Δt thực"]
        DESK["Desktop Kiosk HUD (attendance_app.py)<br/>OpenCV + Pillow Unicode 1280×720"]
        ENR["Công cụ Thu thập 5 Hướng (enroll_app.py)<br/>Hướng dẫn mũi tên Trái / Phải / Ngửa / Cúi"]
        WEB["Cổng Quản trị Web USTH ERP (web_app.py + web/)<br/>FastAPI + MJPEG Stream + Quản lý Hồ sơ & Báo cáo"]
    end

    subgraph CV["TẦNG 2: LÕI THỊ GIÁC MÁY TÍNH THỜI GIAN THỰC (MAIN VISION THREAD)"]
        MOG["1. Cổng Đánh thức Trừ nền (MOG2)<br/>Tự nghỉ < 3% CPU khi phòng trống"]
        CLAHE["2. Chuẩn hóa Ánh sáng (YCbCr + CLAHE)<br/>Cân bằng tương phản cục bộ kênh sáng Y"]
        DET["3. Phát hiện Mặt & 5 Điểm mốc<br/>YuNet Anchor-free CNN / Haar Cascade + NMS"]
        SORT["4. Theo vết Đa đối tượng Thích ứng Δt<br/>Kalman Filter 7 chiều + Thuật toán Hungarian"]
        PIN["5a. Cổng Khoảng cách 3D Pinhole<br/>Zc = (fx · W_real) / w_px ∈ [40, 145 cm]"]
        LIVE["5b. Bắt Cử chỉ Vẫy tay & Chống Giả mạo<br/>YCbCr Skin Mask + Farnebäck Optical Flow"]
        QUAL["6a. Chấm điểm Chất lượng & Bộ đệm Top-3<br/>Phương sai Laplacian + Góc mặt 5-Landmarks"]
    end

    subgraph REC["TẦNG 3: NHẬN DIỆN BẤT ĐỒNG BỘ & LƯU TRỮ CỤC BỘ (WORKER & STORAGE)"]
        ALIGN["6b. Căn chỉnh Hình học 5 Điểm mốc<br/>Similarity Affine Transform -> 112×112"]
        SFACE["Trích xuất & Gộp Vector Đặc trưng<br/>SFace CNN 128-D (L2-Normalized Centroid)"]
        MATCH["Đối sánh Danh tính & Khóa Cooldown<br/>Brute-Force (<200 mẫu) / FLANN KD-Tree (50.000+ mẫu)"]
        DB[("SQLite3 (WAL Mode)<br/>students • face_embeddings • attendance_logs")]
        FILES[("Lưu trữ Tệp Cục bộ<br/>enrolled_faces/ • snapshots/ • Excel .xlsx / .zip")]
    end

    CAM --> MOG
    MOG -- "Phòng trống" --> DESK
    MOG -- "Có chuyển động" --> CLAHE --> DET --> SORT --> PIN
    PIN -- "Ở xa > 145 cm" --> DESK
    PIN -- "Trong vùng chào" --> LIVE --> QUAL
    QUAL -- "Đạt cử chỉ chào + Top-3 frames" --> ALIGN --> SFACE --> MATCH
    MATCH <--> DB
    MATCH --> FILES
    ENR --> ALIGN
    CV --> DESK
    CV --> WEB
    DB <--> WEB
```

### 1.2. Máy Trạng thái Theo vết Đối tượng (`TrackPhase` State Machine)

Mỗi khuôn mặt được bộ theo vết `SORT` gán một `track_id` cố định và đi qua máy trạng thái xác định trong [`src/state_machine.py`](src/state_machine.py):

```mermaid
stateDiagram-v2
    [*] --> FAR_IGNORED: Zc > 145 cm (Ngồi xa dưới lớp)
    [*] --> TOO_CLOSE: Zc < 40 cm (Đứng quá sát)
    FAR_IGNORED --> WAITING_GREETING: Bước vào vùng 40–145 cm
    TOO_CLOSE --> WAITING_GREETING: Lùi về vùng 40–145 cm
    [*] --> WAITING_GREETING: Xuất hiện trong vùng chuẩn
    WAITING_GREETING --> SPOOF_REJECTED: Phát hiện chuyển động cứng toàn khối (Lắc ảnh ĐT)
    SPOOF_REJECTED --> WAITING_GREETING: Hết thời gian cảnh báo (2.0s)
    WAITING_GREETING --> VERIFYING: Xác nhận Vẫy tay / Nhìn thẳng + Có mẫu sắc nét
    VERIFYING --> CONFIRMED: Cosine >= θ & Chưa trong Cooldown (Ghi SQLite + Snapshot)
    VERIFYING --> ALREADY_CHECKED_IN: Cosine >= θ nhưng đang trong thời gian Cooldown
    VERIFYING --> UNKNOWN_RETRY: Cosine < θ (Cho phép thử lại)
    UNKNOWN_RETRY --> WAITING_GREETING: Thu thập lại khung hình mới
```

---

## 2. Chi tiết Pipeline Thị giác Máy tính 6 Tầng

1. **Đánh thức Thông minh bằng Trừ nền (`Background Subtraction - MOG2`):** Phân tích mặt nạ tiền cảnh trên khung hình thu nhỏ `160×90` (`< 0.2 ms`). Khi tỷ lệ chuyển động dưới ngưỡng `0.8%` liên tục `5 giây` và không có `track` hoạt động, hệ thống tạm ngưng mạng CNN để hạ tải CPU xuống `< 3%`, tự động thức dậy ngay ở frame đầu tiên có người bước tới.
2. **Khử Ngược sáng Phòng học (`YCbCr + CLAHE`):** Tách riêng kênh độ sáng $Y$ khỏi hai kênh sắc độ $(C_b, C_r)$ và chỉ cân bằng tương phản cục bộ `CLAHE` trên kênh $Y$. Khuôn mặt đứng ngược ánh sáng cửa sổ hoặc đèn chiếu sáng rõ chi tiết mắt–mũi–miệng mà không làm biến dạng thông tin màu da.
3. **Cổng Khoảng cách 3D Camera Lỗ kim (`Pinhole Camera Model`):** Ước lượng khoảng cách thực $Z_c = \frac{f_{\text{eff}} \cdot W_{\text{real}}}{w_{\text{px}}}$ (với bề rộng khuôn mặt trung bình $W_{\text{real}} = 15.0\text{ cm}$, hỗ trợ hiệu chuẩn nóng tiêu cự $f_x$ ở cự ly chuẩn `70 cm`). Tự động loại bỏ sinh viên ngồi phía xa ngoài phạm vi `40 – 145 cm`.
4. **Theo vết Đa đối tượng Thích ứng $\Delta t$ (`Time-Adaptive SORT`):** Tự cài đặt bộ lọc **Kalman 7 biến trạng thái** $\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^T$ cập nhật ma trận chuyển trạng thái $\mathbf{F}(\Delta t)$ theo thời gian thực giữa hai khung hình, ghép cặp tối ưu bằng **thuật toán Hungarian** trên ma trận chi phí $1 - \text{IoU}$ kèm cơ chế bù khoảng cách tâm khi webcam tụt FPS trong phòng thiếu sáng.
5. **Nhận diện Cử chỉ "Vẫy tay Chào" & Chống Giả mạo Chủ động (`YCbCr Skin + Dense Optical Flow`):**
   - Tách mặt nạ nhị phân vùng da bàn tay ở hai bên thái dương–vai (loại trừ hộp mặt–cổ ở giữa) và tính trường vector dòng quang học đặc **Farnebäck** $(u, v)$.
   - Xác nhận cử chỉ khi vận tốc ngang trung bình vùng da tay $\bar{u}_{\text{hand}}(t)$ đổi chiều trái $\leftrightarrow$ phải tối thiểu `2 lần` trong cửa sổ trượt `1.35 giây`.
   - **Chặn điểm danh hộ bằng điện thoại:** Đối chứng năng lượng dao động bàn tay $\text{RMS}(u_{\text{hand}})$ với dao động hộp mặt $\text{RMS}(u_{\text{face}})$. Nếu kẻ gian cầm điện thoại lắc ảnh/video trước camera, cả mặt và tay di chuyển cứng cùng một khối ($\text{RMS}(u_{\text{hand}}) < 2.2 \cdot \text{RMS}(u_{\text{face}})$) $\implies$ hệ thống khóa ngay và phát cảnh báo đỏ **`SPOOFING BLOCKED`**.
6. **Lọc Khung hình Nét nhất (`Laplacian / Sobel`), Căn chỉnh `5-Point Affine` (`112×112`) & Đối sánh `SFace 128-D + FLANN KD-Tree`:**
   - Tính phương sai toán tử Laplacian $\text{Var}(\nabla^2 I)$ trên vùng trung tâm mặt để loại bỏ ảnh nhòe chuyển động; giữ lại **Top-3 khung hình** có điểm chất lượng tổng hợp cao nhất cho mỗi `track_id`.
   - Giải phép biến đổi **Similarity Affine 4 bậc tự do** (`cv2.estimateAffinePartial2D` với `LMEDS`) đưa 5 điểm mốc mắt–mũi–miệng về tọa độ chuẩn `112×112`.
   - Trích xuất và chuẩn hóa L2 vector trung bình trên Top-3 frames từ mạng **SFace (`128-D`)**, tra cứu qua **Brute-Force** (lớp nhỏ `< 200` mẫu) hoặc tự động dựng cây chỉ mục **FLANN KD-Tree** (quy mô công nghiệp `50.000+` vector trong `~0.02 ms`), kết hợp khóa **Cooldown** chống ghi trùng.

---

## 3. Các Công nghệ, Mô hình AI, Thuật toán & Nguồn Trích dẫn

Toàn bộ mô hình học sâu, thuật toán thị giác máy tính và thư viện phần mềm sử dụng trong dự án đều có nguồn gốc rõ ràng và giấy phép mã nguồn mở minh bạch:

### 3.1. Trọng số Mô hình AI & Thị giác Máy tính (Pre-trained Models & Provenance)

| Mô hình / Tệp trọng số | Công dụng trong Hệ thống | Nguồn Chính thức & Bài báo Khoa học Gốc | Giấy phép |
| :--- | :--- | :--- | :---: |
| **YuNet Face Detector**<br>`models/face_detection_yunet.onnx`<br>*(~227 KB)* | Bộ phát hiện khuôn mặt CNN không neo (*Anchor-free*) chạy chính thời gian thực (~73 FPS trên CPU), xuất đồng thời khung bao khuôn mặt và tọa độ **5 điểm mốc** (*2 mắt, đỉnh mũi, 2 khóe miệng*). | • Nguồn trọng số: [OpenCV Zoo — `face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)<br>• Bài báo: W. Wu, H. Peng, S. Yu, *"YuNet: A Tiny Millisecond-level Face Detector"*, Machine Intelligence Research (MIR), vol. 20, pp. 656–665, 2023. | MIT |
| **SFace Recognizer**<br>`models/face_recognition_sface.onnx`<br>*(~36.9 MB)* | Mạng CNN trích xuất vector đặc trưng khuôn mặt **128 chiều** chuẩn hóa L2 ($\|\mathbf{e}\|_2 = 1$) từ ảnh mặt đã căn chỉnh `112×112`, dùng để đăng ký hồ sơ Face ID và đối sánh danh tính bằng độ tương đồng Cosine. | • Nguồn trọng số: [OpenCV Zoo — `face_recognition_sface_2021dec.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)<br>• Bài báo: Y. Zhong, W. Deng, J. Hu, D. Zhao, X. Li, D. Wen, *"SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition"*, IEEE Transactions on Image Processing (TIP), vol. 30, pp. 2587–2598, 2021. | Apache-2.0 |
| **Viola-Jones Haar Cascade**<br>`models/haarcascade_frontalface_default.xml`<br>*(~941 KB)* | Bộ phát hiện khuôn mặt kinh điển dựa trên đặc trưng Haar-like, Ảnh tích phân (*Integral Image*) và chuỗi tầng phân loại *AdaBoost*; tích hợp để chuyển đổi nóng so sánh trực tiếp (`Phím H`) và làm baseline trong Thực nghiệm 1. | • Nguồn trọng số: [OpenCV Official Repository — `haarcascades`](https://github.com/opencv/opencv/tree/4.x/data/haarcascades)<br>• Bài báo: P. Viola, M. Jones, *"Rapid Object Detection using a Boosted Cascade of Simple Features"*, IEEE CVPR, vol. 1, pp. I-511–I-518, 2001. | Apache-2.0 |

---

### 3.2. Các Thuật toán Thị giác Máy tính Cốt lõi Tự Cài đặt (Core CV Algorithms & Academic Citations)

| Thuật toán / Kỹ thuật | Tệp Cài đặt | Công dụng Cụ thể trong Hệ thống | Tài liệu / Công trình Tham khảo Gốc |
| :--- | :--- | :--- | :--- |
| **Trừ nền Hỗn hợp Gauss Thích ứng (`MOG2`)** | [`src/preprocessing.py`](src/preprocessing.py) | Phát hiện chuyển động tiền cảnh ở độ phân giải thấp để tự động đưa Kiosk vào chế độ ngủ tiết kiệm điện khi phòng học trống và đánh thức tức thì khi có người bước vào. | Z. Zivkovic, *"Improved Adaptive Gaussian Mixture Model for Background Subtraction"*, IEEE ICPR, vol. 2, pp. 28–31, 2004. |
| **Không gian màu `YCbCr` & Cân bằng Tương phản Cục bộ `CLAHE`** | [`src/preprocessing.py`](src/preprocessing.py) | 1) Cân bằng sáng cục bộ có giới hạn độ khuếch đại nhiễu trên kênh $Y$ để xử lý ngược sáng phòng học.<br>2) Phân vùng màu da bàn tay trong miền sắc độ $(C_b, C_r)$ bất biến theo cường độ sáng. | • K. Zuiderveld, *"Contrast Limited Adaptive Histogram Equalization"*, Graphics Gems IV, Academic Press, pp. 474–485, 1994.<br>• D. Chai, K. N. Ngan, *"Face Segmentation Using Skin-Color Map in Videophone Applications"*, IEEE TCSVT, 1999. |
| **Mô hình Camera Lỗ kim (`Pinhole Model`) & Ước lượng Tư thế Đầu 3D** | [`src/geometry_3d.py`](src/geometry_3d.py)<br>[`enroll_app.py`](enroll_app.py) | 1) Đo khoảng cách thực $Z_c$ (cm) từ bề rộng pixel khuôn mặt để lọc vùng điểm danh `40–145 cm`.<br>2) Tính độ bất đối xứng ngang (*Yaw*), tỉ lệ chiếu dọc (*Pitch*) và góc nghiêng (*Roll*) từ 5 điểm mốc để dẫn hướng mũi tên thu thập 5 góc mặt (*Thẳng, Trái, Phải, Ngửa lên, Cúi xuống*). | R. Hartley, A. Zisserman, *"Multiple View Geometry in Computer Vision"*, 2nd ed., Cambridge University Press, 2004 (Chapter 6: Camera Models). |
| **Căn chỉnh Khuôn mặt 5 Điểm mốc (`5-Point Similarity Affine Alignment`)** | [`src/geometry_3d.py`](src/geometry_3d.py) | Khử hoàn toàn độ nghiêng đầu và co giãn tỷ lệ khuôn mặt về khung chuẩn `112×112` khớp với không gian huấn luyện của họ mô hình ArcFace / SFace (giúp tăng độ chính xác nhận diện khi nghiêng đầu từ `34.3%` lên `74.3%+`). | J. Deng, J. Guo, N. Xue, S. Zafeiriou, *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition"*, IEEE/CVF CVPR, pp. 4690–4699, 2019. |
| **Theo vết Đa đối tượng Thích ứng Thời gian (`Time-Adaptive SORT`: Kalman + Hungarian)** | [`src/tracker.py`](src/tracker.py) | Dự đoán vị trí hộp mặt bằng bộ lọc Kalman 7 chiều theo $\Delta t$ thực tế và liên kết dữ liệu tối ưu bằng thuật toán Hungarian; duy trì ổn định `track_id` để gom mẫu đa khung hình và không phải chạy lại CNN trên từng frame. | • A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft, *"Simple Online and Realtime Tracking"*, IEEE ICIP, pp. 3464–3468, 2016.<br>• R. E. Kalman, *"A New Approach to Linear Filtering and Prediction Problems"*, ASME J. Basic Eng., 1960.<br>• H. W. Kuhn, *"The Hungarian Method for the Assignment Problem"*, Naval Research Logistics Quarterly, 1955. |
| **Dòng Quang học Đặc (`Farnebäck Dense Optical Flow`) & Chống Giả mạo Khối cứng** | [`src/greeting_liveness.py`](src/greeting_liveness.py) | Ước lượng trường chuyển động 2 chiều $(u, v)$ qua khai triển đa thức bậc hai giữa 2 frame liên tiếp để nhận diện bàn tay vẫy chào và phát hiện hành vi lắc ảnh/điện thoại giả mạo có vận tốc mặt đồng pha với tay. | G. Farnebäck, *"Two-Frame Motion Estimation Based on Polynomial Expansion"*, Scandinavian Conference on Image Analysis (SCIA), LNCS vol. 2749, pp. 363–370, 2003. |
| **Chấm điểm Độ sắc nét Đạo hàm (`Laplacian / Sobel`) & Gộp Vector `Top-K`** | [`src/quality.py`](src/quality.py)<br>[`src/recognizer.py`](src/recognizer.py) | Đo độ biến thiên tần số cao ở vùng trung tâm mặt để loại bỏ ảnh nhòe chuyển động (*Motion Blur*), chọn 3 frame sắc nét & chính diện nhất của mỗi người rồi lấy trung bình chuẩn hóa L2 vector đặc trưng. | J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, J. Fernández-Valdivia, *"Diatom Autofocusing in Brightfield Microscopy: A Comparative Study"*, IEEE ICPR, vol. 3, pp. 314–317, 2000. |
| **Tìm kiếm Láng giềng Gần nhất Xấp xỉ (`FLANN KD-Tree`)** | [`src/recognizer.py`](src/recognizer.py) | Tổ chức không gian vector 128 chiều bằng rừng cây phân hoạch `KD-Tree` ngẫu nhiên, dựa trên quan hệ tương đương $\|\mathbf{a}-\mathbf{b}\|_2^2 = 2 - 2\cos(\mathbf{a},\mathbf{b})$ với vector đơn vị để tra cứu hàng chục nghìn nhân sự dưới `0.03 ms`. | M. Muja, D. G. Lowe, *"Fast Approximate Nearest Neighbors with Automatic Algorithm Configuration"*, VISAPP, pp. 331–340, 2009. |
| **Đặc trưng Hướng Đạo hàm (`HOG - Histogram of Oriented Gradients`)** | [`src/hog_features.py`](src/hog_features.py) | Tự cài đặt bộ mô tả đặc trưng thủ công `1.764 chiều` (lưới Cell `8×8`, `9 bins` không dấu $[0^\circ, 180^\circ)$, chuẩn hóa khối `2×2` L2-Hys) làm baseline đối chiếu với mạng học sâu SFace trên đường cong ROC & Precision–Recall. | N. Dalal, B. Triggs, *"Histograms of Oriented Gradients for Human Detection"*, IEEE CVPR, vol. 1, pp. 886–893, 2005. |
| **Phương pháp Đánh giá Thực nghiệm & Nghiên cứu Cắt giảm (`Ablation Study`)** | [`benchmarks/run_all_benchmarks.py`](benchmarks/run_all_benchmarks.py) | Đo lường định lượng qua *Hit Rate (Recall)*, *False Alarm Rate (FPR)*, *Precision–Recall*, *F1-Score*, *Balanced Error Rate (BER)*, *ROC-AUC* và bảng *Ablation Study* bóc tách đóng góp của từng khối kỹ thuật. | Khung bài giảng học phần *Computer Vision* & phương pháp đánh giá thực nghiệm *TableSegNet* — TS. Nguyễn Đức Dũng (Viện Công nghệ Thông tin - VAST / USTH). |

---

### 3.3. Ngăn xếp Phần mềm & Thư viện Phụ trợ (Software Stack & Libraries)

| Công nghệ / Thư viện | Phiên bản | Công dụng trong Hệ thống | Nguồn Chính thức & Giấy phép |
| :--- | :---: | :--- | :--- |
| **Python** | `3.10 – 3.15+` | Ngôn ngữ phát triển toàn bộ pipeline xử lý ảnh, máy trạng thái đa luồng, REST API và bộ công cụ thực nghiệm. | [python.org](https://www.python.org/) — PSF License |
| **OpenCV Contrib (`opencv-contrib-python`)** | `>= 4.9.0` | Thư viện lõi thực thi inference ONNX (`FaceDetectorYN`, `FaceRecognizerSF`), `CascadeClassifier`, `CLAHE`, `MOG2`, `KalmanFilter`, `calcOpticalFlowFarneback`, biến đổi Affine, `flann_Index` và thu phát luồng camera/video. | [opencv.org](https://opencv.org/) / [GitHub](https://github.com/opencv/opencv) — Apache-2.0 |
| **NumPy** | `>= 1.26.0` | Tính toán đại số tuyến tính vector hóa tốc độ cao: ma trận IoU, tích vô hướng Cosine Similarity hàng loạt, chuẩn hóa L2, lượng tử hóa bin HOG và đọc/ghi tệp ảnh đường dẫn Unicode trên Windows. | [numpy.org](https://numpy.org/) — BSD-3-Clause |
| **SciPy** | `>= 1.11.0` | Giải bài toán phân công tối ưu Hungarian (`scipy.optimize.linear_sum_assignment`) trong thuật toán theo vết đa đối tượng `SORT`. | [scipy.org](https://scipy.org/) — BSD-3-Clause |
| **Scikit-learn** | `>= 1.4.0` | Tính đường cong `roc_curve`, `precision_recall_curve`, diện tích `auc` và cung cấp tập dữ liệu khuôn mặt người thật `Olivetti Faces` (*AT&T Laboratories Cambridge*) khi chạy benchmark độc lập. | [scikit-learn.org](https://scikit-learn.org/) — BSD-3-Clause |
| **Pillow (`PIL`)** | `>= 10.2.0` | Kết xuất phông chữ Tiếng Việt Unicode sắc nét (`Segoe UI` / `Arial` / `DejaVuSans`) lên giao diện Kiosk HUD `1280×720` và màn hình thu thập dữ liệu. | [python-pillow.org](https://python-pillow.org/) — MIT-CMU |
| **FastAPI + Uvicorn + Python-Multipart** | `>= 0.110` / `>= 0.29` | Máy chủ Web ASGI cục bộ hiệu năng cao phục vụ giao diện quản trị Offline, truyền phát luồng hình ảnh thời gian thực `MJPEG` (`/video_feed`) và xử lý tải lên hàng loạt biểu mẫu Excel/Ảnh/ZIP. | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) & [uvicorn.org](https://www.uvicorn.org/) — MIT / BSD-3-Clause |
| **Vanilla HTML5 / CSS3 / JS (USTH ERP UI)** | Chuẩn ES6+ | Giao diện Web lấy cảm hứng từ hệ thống **Cổng Học vụ ERP USTH** (`web/index.html`, `web/styles.css`, `web/app.js`), viết tự chủ **100% không dùng CDN ngoài** để hoạt động mượt ngay cả khi ngắt mạng hoàn toàn. | Thiết kế nội bộ dựa trên nhận diện thương hiệu USTH & repo [`SmartClass_FaceAttendance`](https://github.com/lebatiep/SmartClass_FaceAttendance) |
| **SQLite3 (`WAL Mode`)** | Tích hợp Python | Cơ sở dữ liệu quan hệ nhúng đa luồng (`Write-Ahead Logging`) lưu trữ danh sách sinh viên, các blob vector đặc trưng `float32` 128 chiều theo từng góc mặt và lịch sử điểm danh theo ngày. | [sqlite.org](https://www.sqlite.org/) — Public Domain |
| **OpenPyXL** | `>= 3.1.2` | Tự động dò tiêu đề đọc danh sách lớp từ file Excel nhà trường (`.xlsx`) và xuất bảng báo cáo điểm danh định dạng chuyên nghiệp có tô màu **CÓ MẶT / VẮNG MẶT**. | [openpyxl.readthedocs.io](https://openpyxl.readthedocs.io/) — MIT |
| **Matplotlib** | `>= 3.8.0` | Tự động vẽ và xuất 4 bộ đồ thị thực nghiệm chuẩn bài báo khoa học ở độ phân giải in ấn `300 DPI`. | [matplotlib.org](https://matplotlib.org/) — PSF / BSD-compatible |
| **PyYAML** | `>= 6.0.1` | Quản lý tập trung toàn bộ siêu tham số hệ thống qua tệp [`config.yaml`](config.yaml). | [pyyaml.org](https://pyyaml.org/) — MIT |
| **Pytest + Requests** | `>= 8.0.0` | Bộ kiểm thử tự động đơn vị và tích hợp (*10 kịch bản End-to-End*) kiểm chứng toàn bộ công thức hình học, chống giả mạo, CSDL, xuất báo cáo và Web module. | [pytest.org](https://docs.pytest.org/) — MIT |

---

## 4. Cấu trúc Thư mục Dự án

```text
Attendance/
├── config.yaml                       # Cấu hình tập trung (Camera, CLAHE, YuNet, Pinhole, Optical Flow, SFace, FLANN)
├── requirements.txt                  # Danh sách thư viện Python
├── attendance_app.py                 # Ứng dụng Kiosk Điểm danh Desktop (1280×720 HUD chuẩn máy chiếu)
├── enroll_app.py                     # Công cụ Thu thập Khuôn mặt 5 hướng có mũi tên & Nhập Excel/Thư mục CLI
├── web_app.py                        # Máy chủ FastAPI Cổng Quản trị & Kiosk Web Offline (tự động mở cổng 8080)
├── 1_Cai_Dat_Moi_Truong.bat          # Script 1 chạm khởi tạo .venv, cài thư viện & kiểm định mô hình ONNX
├── 2_Thu_Thap_Du_Lieu_Lop.bat        # Script mở nhanh công cụ thu thập khuôn mặt qua Webcam
├── 3_Chay_Kiosk_Diem_Danh.bat        # Script mở nhanh màn hình Kiosk điểm danh Desktop
├── 4_Chay_Web_Dashboard.bat          # Script mở nhanh Cổng Quản trị Web USTH ERP Offline
├── 5_Chay_Thuc_Nghiem_Bao_Cao.bat    # Script chạy 4 thực nghiệm khoa học & sinh biểu đồ 300 DPI
│
├── web/                              # Giao diện Web chuẩn USTH ERP chạy hoàn toàn Offline (Zero-CDN)
│   ├── index.html                    # Bố cục 4 phân khu: Điểm danh, Thu thập 5 hướng, Danh sách SV, Lịch sử & Cấu hình
│   ├── styles.css                    # Hệ thống thiết kế USTH ERP tự chủ hoàn toàn
│   └── app.js                        # Điều khiển luồng MJPEG, đối chiếu ảnh, nhập/xuất hàng loạt & lọc tìm kiếm
│
├── src/                              # Thư viện lõi Thị giác Máy tính & Cơ sở dữ liệu
│   ├── camera.py                     # Đọc Camera bất đồng bộ (ThreadedCamera) & Luồng giả lập (SyntheticGreetingStream)
│   ├── config_loader.py              # Đọc/hợp nhất cấu hình config.yaml & quản lý đường dẫn
│   ├── preprocessing.py              # Cân bằng sáng YCbCr-CLAHE, lọc mặt nạ da YCbCr & Cổng trừ nền MOG2
│   ├── detector.py                   # Wrapper thống nhất YuNet ONNX & Haar Cascade (an toàn đa luồng + NMS)
│   ├── geometry_3d.py                # Khoảng cách Pinhole 3D, tư thế đầu 5-Landmarks (Yaw/Pitch/Roll) & Affine 112×112
│   ├── quality.py                    # Đo độ nét Laplacian/Sobel & Bộ đệm chọn Top-K frame tốt nhất
│   ├── tracker.py                    # Tự cài đặt Time-Adaptive SORT (7D Kalman Filter + Hungarian Assignment)
│   ├── greeting_liveness.py          # Bắt cử chỉ Vẫy tay chào & Chống giả mạo Optical Flow / Nhìn thẳng nhanh
│   ├── hog_features.py               # Tự cài đặt bộ trích xuất đặc trưng HOG 1.764 chiều (L2-Hys)
│   ├── recognizer.py                 # Trích xuất SFace 128-D, gộp L2-Centroid & tra cứu Brute-Force / FLANN KD-Tree
│   ├── state_machine.py              # Bộ điều phối Pipeline bất đồng bộ, quản lý phiên Track & Cooldown
│   ├── database.py                   # Quản trị SQLite3 (WAL Mode) & Xuất báo cáo Excel (.xlsx) / CSV UTF-8-SIG
│   ├── roster.py                     # Tự động nhận diện tiêu đề & nạp danh sách lớp từ file Excel (.xlsx)
│   └── ui_renderer.py                # Kết xuất giao diện tối giản cho cả Desktop Kiosk (1280×720) & Web Viewport (16:9)
│
├── models/                           # Trọng số mô hình đi kèm sẵn cho môi trường Offline
│   ├── download_models.py            # Công cụ tải dự phòng & kiểm định nạp OpenCV DNN
│   ├── face_detection_yunet.onnx
│   ├── face_recognition_sface.onnx
│   └── haarcascade_frontalface_default.xml
│
├── data/                             # Dữ liệu vận hành cục bộ (được bảo vệ qua .gitignore)
│   ├── attendance.db                 # Cơ sở dữ liệu SQLite
│   ├── enrolled_faces/               # Ảnh gốc, ảnh căn chỉnh 112×112 & meta.json theo từng MSV
│   ├── snapshots/                    # Ảnh chụp bằng chứng khoảnh khắc điểm danh thành công
│   └── exports/                      # Bảng báo cáo điểm danh Excel (.xlsx) & CSV xuất theo buổi
│
├── benchmarks/                       # Thực nghiệm định lượng & Biểu đồ khoa học
│   ├── run_all_benchmarks.py         # Chạy tự động 4 thí nghiệm trên dữ liệu lớp (hoặc Olivetti Faces)
│   ├── BENCHMARK_REPORT.md           # Báo cáo tổng hợp bảng số liệu thực nghiệm
│   └── plots/                        # 4 biểu đồ PNG độ phân giải 300 DPI
│
└── tests/
    └── test_attendance_system.py     # Bộ 10 bài kiểm thử đơn vị & tích hợp tự động (Pytest)
```

---

## 5. Hướng dẫn Cài đặt & Sử dụng

### Bước 1: Cài đặt Môi trường (Chỉ làm 1 lần đầu)
```bash
git clone https://github.com/lebatiep/Attendance.git
cd Attendance
```
* **Trên Windows:** Nháy đúp chạy **`1_Cai_Dat_Moi_Truong.bat`** *(tự động tạo `.venv`, cài thư viện và kiểm định 3 mô hình trong `models/`)*.
* **Hoặc chạy bằng dòng lệnh:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  python models/download_models.py
  ```
* *Lưu ý trên Laptop MSI GF63 Thin:* Nếu Windows báo chưa thấy Webcam, hãy nhấn tổ hợp phím cứng **`Fn + F6`** để bật nguồn Camera tích hợp.

---

### Bước 2: Sử dụng qua Cổng Quản trị Web USTH ERP Offline (Khuyên dùng — Đầy đủ tính năng nhất)
Nháy đúp **`4_Chay_Web_Dashboard.bat`** (hoặc chạy `.venv\Scripts\python.exe web_app.py`). Hệ thống tự động chọn cổng trống (mặc định **`http://127.0.0.1:8080`**) và mở trình duyệt với 4 phân khu trực quan:

1. **Tab `Danh sách Sinh viên` — Nhập danh sách lớp & Quản lý hồ sơ:**
   - Bấm **`+ Nhập hàng loạt (Excel / Ảnh / ZIP)`**: Tải lên file Excel danh sách lớp của trường (cột `MSV`, `Họ và tên`, `Lớp` — có sẵn nút *Tải file Excel mẫu*), hoặc kéo thả cùng lúc hàng chục ảnh thẻ (`MSV.jpg` / `MSV_Họ tên.jpg`) hay gói `.zip`.
   - Hỗ trợ lọc theo Lớp, lọc trạng thái (*Đã có Face ID / Chưa thu thập / Có mặt / Vắng*), tìm nhanh MSV có tô sáng từ khóa, tìm họ tên không dấu, thêm/sửa/xóa lẻ hoặc xóa hàng loạt, và xuất **Gói dữ liệu lớp (`.zip`)** để sao lưu offline.
2. **Tab `Thu thập Khuôn mặt` — Dẫn hướng 5 góc mặt trực tiếp hoặc Tải ảnh:**
   - Gõ **`MSV`** (tự động điền Họ tên & Lớp từ danh sách đã nạp, hoặc gõ tên mới để thêm trực tiếp).
   - Chọn **Bắt đầu chụp 5 góc mặt từ Webcam**: Khung camera hiển thị khung 4 góc tối giản kèm mũi tên chỉ hướng lần lượt **1. Nhìn thẳng $\to$ 2. Quay trái $\to$ 3. Quay phải $\to$ 4. Ngửa lên $\to$ 5. Cúi xuống** và tự động chụp khi đạt góc chuẩn. Hoặc chọn tải lên 1–8 ảnh chân dung có sẵn.
3. **Tab `Điểm danh Hôm nay` — Kiosk Camera & Đối chiếu Cặp ảnh:**
   - Sinh viên bước vào vùng `40–145 cm` trước màn hình và vẫy tay chào để điểm danh.
   - Xem trực tiếp danh sách **Đã có mặt** (bấm vào cặp ảnh để mở cửa sổ phóng to đối chiếu *Ảnh hồ sơ gốc* và *Ảnh lúc điểm danh*), chuyển sang tab **Chưa điểm danh** để kiểm tra sinh viên vắng hoặc bấm **Điểm danh tay**, và tải ngay file **Excel (`.xlsx`)** phân màu Có mặt / Vắng mặt.
4. **Tab `Lịch sử & Cấu hình`:** Tra cứu lại nhật ký và xuất báo cáo Excel/CSV của các ngày học trước; tinh chỉnh trực tiếp nguồn Camera, ngưỡng Cosine $\theta$, thời gian Cooldown, khoảng cách Pinhole và chế độ tiết kiệm CPU.

---

### Bước 3: Sử dụng qua Giao diện Desktop Kiosk & CLI (Tối ưu trình chiếu HDMI `1280×720`)

* **Nạp danh sách Excel & Thu thập 5 hướng bằng cửa sổ Desktop:**
  ```powershell
  .venv\Scripts\python.exe enroll_app.py --roster danh_sach_lop.xlsx
  ```
  *(Từ các lần sau chỉ cần nháy đúp **`2_Thu_Thap_Du_Lieu_Lop.bat`**, gõ `MSV` rồi nhấn `Enter` để chụp 5 hướng; hoặc nhập hàng loạt từ thư mục ảnh bằng `python enroll_app.py --import-folder duong_dan_anh`).*

* **Khởi chạy màn hình Kiosk Điểm danh `1280×720`:**
  Nháy đúp **`3_Chay_Kiosk_Diem_Danh.bat`** (hoặc `.venv\Scripts\python.exe attendance_app.py`).  
  Để chạy thử trên tệp video có sẵn hoặc chế độ giả lập không cần Webcam:
  ```powershell
  .venv\Scripts\python.exe attendance_app.py --source video_cua_lop.mp4
  .venv\Scripts\python.exe attendance_app.py --source synthetic --debug
  ```

#### Bảng phím tắt điều khiển trực tiếp trên cửa sổ Desktop Kiosk

| Phím | Chức năng Điều khiển | Ý nghĩa Kỹ thuật & Trình diễn |
| :---: | :--- | :--- |
| **`M`** | Đổi chế độ **`VẪY TAY CHÀO`** $\leftrightarrow$ **`NHÌN THẲNG NHANH`** | Chuyển linh hoạt giữa Kiosk chống giả mạo và Cổng kiểm soát nhanh (`0.55s`) |
| **`D`** | Bật / Tắt lớp phủ **`DEBUG CV`** | Trực quan hóa mặt nạ da `YCbCr`, trường mũi tên `Optical Flow`, `5 Landmarks` & ảnh `112×112` |
| **`C`** | Bật / Tắt **`YCbCr-CLAHE`** | So sánh trực tiếp A/B hiệu quả khử ngược sáng phòng học |
| **`H`** | Đổi nóng **`YuNet (CNN)`** $\leftrightarrow$ **`Haar Cascade`** | Đối chiếu tốc độ & khả năng bắt góc nghiêng giữa Deep Learning và Viola-Jones |
| **`K`** | Hiệu chuẩn tiêu cự **`Pinhole`** ở `70 cm` | Căn chỉnh tham số $f_x$ trong công thức $Z_c = f_x W / w$ theo webcam thực tế |
| **`R`** | Nạp nóng lại CSDL SQLite & cây `FLANN` | Cập nhật danh sách sinh viên mới mà không cần khởi động lại Kiosk |
| **`E`** | Xuất ngay Báo cáo **Excel (`.xlsx`)** & **`.csv`** | Lưu bảng tổng hợp điểm danh Tiếng Việt phân màu Có mặt / Vắng mặt vào `data/exports/` |
| **`Q` / `ESC`** | Thoát an toàn | Đóng luồng đọc camera và luồng nhận diện nền |

---

## 6. Thực nghiệm Định lượng & Kiểm thử Tự động

### 6.1. Tự động Sinh Đồ thị Báo cáo Khoa học (300 DPI)
Nháy đúp **`5_Chay_Thuc_Nghiem_Bao_Cao.bat`** (hoặc `.venv\Scripts\python.exe benchmarks\run_all_benchmarks.py`). Công cụ tự động ưu tiên chạy trên dữ liệu thật của lớp trong `data/enrolled_faces/` (hoặc tập ảnh khuôn mặt người thật *Olivetti Faces — 40 người × 10 ảnh*) để xuất báo cáo tại [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) kèm 4 biểu đồ `300 DPI`:

1. **Thực nghiệm 1 — Phát hiện khuôn mặt (`Viola-Jones Haar Cascade` vs. `YuNet CNN`):**  
   ![Detector Comparison](benchmarks/plots/1_detector_haar_vs_yunet.png)
2. **Thực nghiệm 2 — `Hand-crafted HOG` vs. `Deep CNN SFace (128-D)` trên đường cong ROC & Precision–Recall:**  
   ![ROC PR Curves](benchmarks/plots/2_roc_pr_hog_vs_cnn.png)
3. **Thực nghiệm 3 — Nghiên cứu cắt giảm (`Ablation Study`: Ngược sáng + Nghiêng đầu + Nhòe chuyển động):**  
   ![Ablation Study](benchmarks/plots/3_ablation_study.png)
4. **Thực nghiệm 4 — Khả năng mở rộng công nghiệp `FLANN KD-Tree` (`50` $\to$ `50.000` vectors) & Tỉ lệ chặn giả mạo:**  
   ![FLANN Scalability](benchmarks/plots/4_flann_industrial_scalability.png)

### 6.2. Chạy Bộ Kiểm thử Tự động (`Pytest`)
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Bộ kiểm thử gồm **10 kịch bản tự động** trong [`tests/test_attendance_system.py`](tests/test_attendance_system.py) kiểm chứng toàn diện từ tiền xử lý `YCbCr-CLAHE`, khoảng cách `Pinhole 3D`, căn chỉnh `5-Point Affine`, lọc nhòe `Laplacian`, theo vết đa đối tượng `Time-Adaptive SORT`, bắt vẫy tay & chặn giả mạo `Optical Flow`, đối sánh `HOG / SFace / FLANN`, lưu trữ `SQLite / Excel` đến luồng giao diện Kiosk & Web.
