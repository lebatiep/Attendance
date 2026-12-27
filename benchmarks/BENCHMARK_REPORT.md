# BÁO CÁO KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG (BENCHMARK REPORT)
> **Tập dữ liệu đánh giá:** `Olivetti Real Human Faces (40 người × 10 ảnh = 400 ảnh)`  
> **Bám sát khung đánh giá môn Thị giác Máy tính — TS. Nguyễn Đức Dũng (VAST)**

---

## 1. Thực nghiệm 1: Phát hiện Khuôn mặt — Cổ điển (Viola-Jones) vs. Deep Learning (YuNet)

| Phương pháp | Chính diện (Recall %) | Nghiêng đầu 24° (Recall %) | Ngược sáng + CLAHE (Recall %) | Thời gian (ms) | Tốc độ (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Haar Cascade** | 98.8% | 61.2% | 100.0% | 17.32 ms | **57.7 FPS** |
| **YuNet CNN** | 100.0% | 100.0% | 100.0% | 20.86 ms | **47.9 FPS** |

![Detector Comparison](plots/1_detector_haar_vs_yunet.png)

---

## 2. Thực nghiệm 2: Feature Engineering (HOG) vs. Feature Learning (SFace CNN) & Chọn Ngưỡng θ*

- Tổng số cặp đối sánh thực tế: **28,680 cặp**
- Diện tích dưới đường cong ROC (**AUC**) của **Hand-crafted HOG**: `0.9102`
- Diện tích dưới đường cong ROC (**AUC**) của **Deep CNN SFace (128-D)**: **`0.9512`**
- Ngưỡng quyết định tối ưu chọn từ thực nghiệm: **`θ* = 0.725`**
  - **Hit Rate (Recall / Sensitivity):** `53.83%`
  - **False Alarm Rate (FP / Neg):** `0.22%`
  - **F1-Score cực đại:** `0.6552`  |  **Balanced Error Rate (BER):** `23.20%`

![ROC and PR Curves](plots/2_roc_pr_hog_vs_cnn.png)

---

## 3. Thực nghiệm 3: Ablation Study (Ngược sáng γ=3.1 + Nghiêng đầu 22° + Nhòe chuyển động)

| Cấu hình Hệ thống | Tỉ lệ Nhận diện Đúng Top-1 (%) | Độ tương đồng Cosine Trung bình |
| :--- | :---: | :---: |
| 1. CNN Thô (1 Frame, Không CLAHE, Không Align) | **31.4%** | `0.3886` |
| 2. + YCbCr-CLAHE (Chuẩn hóa kênh sáng Y) | **34.3%** | `0.4013` |
| 3. + 5-Point Landmark Affine Alignment | **74.3%** | `0.5957` |
| 4. Bản Đầy đủ (+ Top-3 Sharpness Aggregation) | **97.1%** | `0.7454` |

![Ablation Study](plots/3_ablation_study.png)

---

## 4. Thực nghiệm 4: Mở rộng Quy mô Công nghiệp (FLANN) & Chống Giả mạo Vẫy tay

| Số lượng Vector trong CSDL (N) | Brute-Force O(N) (ms/truy vấn) | FLANN KD-Tree (ms/truy vấn) | Hệ số Tăng tốc |
| :---: | :---: | :---: | :---: |
| **50** | 0.019 ms | **0.015 ms** | `1.2×` |
| **250** | 0.059 ms | **0.013 ms** | `4.4×` |
| **1,000** | 0.177 ms | **0.015 ms** | `12.1×` |
| **5,000** | 2.262 ms | **0.017 ms** | `137.1×` |
| **20,000** | 10.401 ms | **0.029 ms** | `364.1×` |
| **50,000** | 26.646 ms | **0.039 ms** | `680.6×` |

- **Tỉ lệ xác nhận thành công cử chỉ Vẫy tay thật (Active Hand-Wave Recall):** **`100.0%`**
- **Tỉ lệ chặn đứng hành vi lắc ảnh/màn hình điện thoại (Rigid Spoof Rejection Rate):** **`100.0%`**

![FLANN Scalability](plots/4_flann_industrial_scalability.png)
