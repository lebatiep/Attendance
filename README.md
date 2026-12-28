# Interactive Greeting & Active Liveness Face Attendance System
### *100% Offline Real-Time Computer Vision Kiosk (`1280×720`) & USTH ERP Web Management Portal*

A real-time biometric classroom attendance platform combining an **HDMI-ready Desktop Kiosk (`1280×720`)** and a **USTH ERP-inspired Offline Web Portal**, engineered to run **100% offline on local CPU hardware** (zero Internet, zero external CDNs, zero cloud APIs, and zero LAN/Wi-Fi dependency).

Instead of relying on a black-box face recognition wrapper that indiscriminately scans passers-by in the background and remains vulnerable to mobile photo/video replay spoofing, this project implements an explicit **6-Stage Computer Vision Pipeline** achieving **30–70+ FPS on standard laptop CPUs** (optimized for **MSI Gaming GF63 Thin**). It integrates **Active Hand-Wave Optical Flow Anti-Spoofing**, **rapid 5-second video enrollment with asynchronous Farthest-Point Keyframe Extraction**, and **bi-directional Excel (`.xlsx`), Video (`.mp4`), & ZIP roster management**.

---

## Table of Contents
1. [System Architecture](#1-system-architecture)
2. [Six-Stage Computer Vision Pipeline](#2-six-stage-computer-vision-pipeline)
3. [Technologies, Pre-trained Models, Algorithms & Citations](#3-technologies-pre-trained-models-algorithms--citations)
4. [Project Structure](#4-project-structure)
5. [Installation & Quick Start](#5-installation--quick-start)
6. [Quantitative Benchmarks & Automated Testing](#6-quantitative-benchmarks--automated-testing)

---

## 1. System Architecture

The system follows a **3-tier Asynchronous Producer–Consumer Architecture**. Both the **Desktop Kiosk** and the **Offline Web Portal** share the same unified vision core (`AttendancePipelineEngine` and `AttendanceDatabase`), while strictly isolating the **Live Attendance Camera Stream (`/video_feed`)** from the **5-Pose Enrollment Viewfinder Stream (`/enroll_feed`)**.

### 1.1. Multi-Tier Architecture & Data Flow

```mermaid
flowchart TD
    subgraph TIER1["TIER 1: ACQUISITION & INTERACTIVE INTERFACES (100% OFFLINE)"]
        CAM["ThreadedCamera (CAP_DSHOW / Video / Synthetic)<br/>Zero-latency latest-frame buffer + Real Δt measurement"]
        DESK["Desktop Kiosk HUD (attendance_app.py)<br/>OpenCV + Pillow Unicode 1280×720"]
        ENR_CLI["5-Second Video Enrollment & Async Keyframer (enroll_app.py)<br/>Laplacian Sharpness + Farthest-Point Pose Keyframe Selection"]
        WEB["USTH ERP Offline Web Portal (web_app.py + web/)<br/>Dedicated /video_feed (Attendance) & /enroll_feed (Enrollment)"]
    end

    subgraph TIER2["TIER 2: REAL-TIME COMPUTER VISION PIPELINE (MAIN VISION THREAD)"]
        MOG["1. MOG2 Motion Wake-up Gate<br/>Idle sleep < 3% CPU when classroom is empty"]
        CLAHE["2. Illumination Normalization (YCbCr + CLAHE)<br/>Local contrast equalization on luminance Y channel"]
        DET["3. Face & 5-Landmark Detection<br/>YuNet Anchor-free CNN / Haar Cascade + NMS"]
        SORT["4. Time-Adaptive Multi-Object Tracking (SORT)<br/>7-D Kalman Filter + Hungarian Assignment"]
        PIN["5a. 3D Pinhole Distance Gate<br/>Zc = (fx · W_real) / w_px ∈ [40, 145 cm]"]
        LIVE["5b. Hand-Wave Gesture & Anti-Spoofing<br/>YCbCr Skin Mask + Farnebäck Dense Optical Flow"]
        QUAL["6a. Sharpness Scoring & Top-3 Frame Buffer<br/>Laplacian Variance + 5-Point Head Pose Score"]
    end

    subgraph TIER3["TIER 3: ASYNCHRONOUS RECOGNITION & LOCAL STORAGE"]
        ALIGN["6b. 5-Point Geometric Face Alignment<br/>Similarity Affine Transform -> 112×112"]
        SFACE["Feature Extraction & Multi-Frame Aggregation<br/>SFace 128-D CNN (L2-Normalized Centroid)"]
        MATCH["Identity Matching & Cooldown Lock<br/>Brute-Force (<200 vecs) / FLANN KD-Tree (50,000+ vecs)"]
        DB[("SQLite3 (WAL Mode)<br/>students • face_embeddings • attendance_logs")]
        FILES[("Local File Storage<br/>enrolled_faces/ • snapshots/ • Excel .xlsx / .zip")]
    end

    CAM --> MOG
    MOG -- "Empty scene" --> DESK
    MOG -- "Motion detected" --> CLAHE --> DET --> SORT --> PIN
    PIN -- "Far > 145 cm" --> DESK
    PIN -- "In greeting zone" --> LIVE --> QUAL
    QUAL -- "Greeting verified + Top-3 frames" --> ALIGN --> SFACE --> MATCH
    MATCH <--> DB
    MATCH --> FILES
    ENR_CLI --> ALIGN
    TIER2 --> DESK
    TIER2 --> WEB
    DB <--> WEB
```

### 1.2. Per-Track Finite State Machine (`TrackPhase`)

Every detected face is assigned a persistent `track_id` by the `Time-Adaptive SORT` tracker and transitions deterministically through the state machine implemented in [`src/state_machine.py`](src/state_machine.py):

```mermaid
stateDiagram-v2
    [*] --> FAR_IGNORED: Zc > 145 cm (Seated in background)
    [*] --> TOO_CLOSE: Zc < 40 cm (Too close to lens)
    FAR_IGNORED --> WAITING_GREETING: Steps into 40–145 cm zone
    TOO_CLOSE --> WAITING_GREETING: Steps back into 40–145 cm zone
    [*] --> WAITING_GREETING: Appears inside active zone
    WAITING_GREETING --> SPOOF_REJECTED: Rigid planar motion detected (Shaking phone photo/video)
    SPOOF_REJECTED --> WAITING_GREETING: Warning timeout (2.0s)
    WAITING_GREETING --> VERIFYING: Hand-Wave / Direct Gaze verified + Sharp samples collected
    VERIFYING --> CONFIRMED: Cosine >= θ & Outside Cooldown (Log SQLite + Save Snapshot)
    VERIFYING --> ALREADY_CHECKED_IN: Cosine >= θ within Cooldown window
    VERIFYING --> UNKNOWN_RETRY: Cosine < θ (Allow clean retry)
    UNKNOWN_RETRY --> WAITING_GREETING: Re-collect sharper frames
```

---

## 2. Six-Stage Computer Vision Pipeline

1. **Smart Motion Wake-up Gate (`MOG2 Background Subtraction`):** Evaluates foreground motion masks on downsampled `160×90` frames (`< 0.2 ms`). When foreground activity stays below `0.8%` for `5 seconds` with zero active tracks, heavy CNN inference pauses automatically (`< 3%` CPU usage) and wakes instantly on the very first frame a student approaches.
2. **Classroom Backlight Compensation (`YCbCr + CLAHE`):** Decouples luminance $Y$ from chrominance $(C_b, C_r)$ and applies Contrast Limited Adaptive Histogram Equalization (`CLAHE`) exclusively on $Y$. Facial landmarks remain sharp against bright windows or projector glare without distorting skin color chromaticity.
3. **3D Pinhole Camera Distance Gating (`Pinhole Model`):** Estimates metric depth $Z_c = \frac{f_{\text{eff}} \cdot W_{\text{real}}}{w_{\text{px}}}$ (using average bizygomatic face width $W_{\text{real}} = 15.0\text{ cm}$ and live one-click focal calibration $f_x$ at `70 cm`). Passively seated students beyond `145 cm` are ignored automatically.
4. **Time-Adaptive Multi-Object Tracking (`Time-Adaptive SORT`):** Custom **7-state Kalman Filter** $\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^T$ that dynamically updates its state-transition matrix $\mathbf{F}(\Delta t)$ using exact inter-frame timestamps, paired with **Hungarian optimal assignment** over $1 - \text{IoU}$ and center-distance fallback under low-light webcam FPS drops.
5. **Active "Hand-Wave Greeting" & Rigid-Motion Anti-Spoofing (`YCbCr Skin + Farnebäck Optical Flow`):**
   - Segments lateral hand-skin regions beside the head/shoulders (excluding the central face-neck column) and computes **Farnebäck Dense Optical Flow** $(u, v)$.
   - Confirms an intentional greeting when mean horizontal hand velocity $\bar{u}_{\text{hand}}(t)$ alternates direction ($\text{Left} \leftrightarrow \text{Right}$) at least `2 times` within a `1.35 s` sliding window.
   - **Mobile Replay Spoof Blocking:** Cross-checks hand oscillation energy $\text{RMS}(u_{\text{hand}})$ against face-box oscillation $\text{RMS}(u_{\text{face}})$. Shaking a phone photo or video produces rigid co-planar motion ($\text{RMS}(u_{\text{hand}}) < 2.2 \cdot \text{RMS}(u_{\text{face}})$) and triggers an immediate **`SPOOFING BLOCKED`** lock.
6. **Sharpest-Frame Selection (`Laplacian Variance`), `5-Point Similarity Affine` Alignment (`112×112`), & `SFace 128-D + FLANN KD-Tree` Matching:**
   - Rejects motion-blurred frames via Laplacian variance $\text{Var}(\nabla^2 I)$ on the central facial ROI and retains a **Top-3 quality buffer** per `track_id`.
   - Solves a **4-DoF Similarity Affine Transform** (`cv2.estimateAffinePartial2D` with `LMEDS`) mapping the 5 facial landmarks onto canonical ArcFace/SFace `112×112` coordinates.
   - Extracts and L2-normalizes the Top-3 centroid embedding via **SFace (`128-D`)**, matching via exact **Brute-Force** (`< 200` vectors) or **FLANN Randomized KD-Tree** (`50,000+` vectors in `~0.02 ms`), guarded by per-student **Cooldown** deduplication.

---

## 3. Technologies, Pre-trained Models, Algorithms & Citations

Every pre-trained neural network, computer vision algorithm, and software library used in this repository has transparent provenance and open-source licensing.

### 3.1. Pre-trained AI & Vision Models (Model Weights & Provenance)

| Model / Weight File | Purpose in System | Official Source & Original Paper | License |
| :--- | :--- | :--- | :---: |
| **YuNet Face Detector**<br>`models/face_detection_yunet.onnx`<br>*(~227 KB)* | Primary real-time anchor-free CNN face detector (~73 FPS on laptop CPU), outputting face bounding boxes and **5 facial landmarks** (*left/right eyes, nose tip, left/right mouth corners*). | • Weights: [OpenCV Zoo — `face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)<br>• Paper: W. Wu, H. Peng, S. Yu, *"YuNet: A Tiny Millisecond-level Face Detector"*, Machine Intelligence Research (MIR), vol. 20, pp. 656–665, 2023. | MIT |
| **SFace Recognizer**<br>`models/face_recognition_sface.onnx`<br>*(~36.9 MB)* | Deep CNN extracting L2-normalized **128-D facial embeddings** ($\|\mathbf{e}\|_2 = 1$) from aligned `112×112` crops for multi-angle enrollment and Cosine Similarity verification. | • Weights: [OpenCV Zoo — `face_recognition_sface_2021dec.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)<br>• Paper: Y. Zhong, W. Deng, J. Hu, D. Zhao, X. Li, D. Wen, *"SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition"*, IEEE Trans. Image Processing (TIP), vol. 30, pp. 2587–2598, 2021. | Apache-2.0 |
| **Viola-Jones Haar Cascade**<br>`models/haarcascade_frontalface_default.xml`<br>*(~941 KB)* | Classical face detector using Haar-like features, Integral Images, and AdaBoost cascades; included for live hot-swap A/B comparison (`Key H`) and Experiment 1 benchmarking. | • Weights: [OpenCV Official Repository — `haarcascades`](https://github.com/opencv/opencv/tree/4.x/data/haarcascades)<br>• Paper: P. Viola, M. Jones, *"Rapid Object Detection using a Boosted Cascade of Simple Features"*, IEEE CVPR, vol. 1, pp. I-511–I-518, 2001. | Apache-2.0 |

---

### 3.2. Core Computer Vision Algorithms & Academic Citations

| Algorithm / Technique | Implementation File | Exact Purpose in System | Primary Academic Reference |
| :--- | :--- | :--- | :--- |
| **Adaptive Gaussian Mixture Background Subtraction (`MOG2`)** | [`src/preprocessing.py`](src/preprocessing.py) | Low-resolution foreground motion gating to put the Kiosk into `< 3%` CPU power-saving sleep when the room is empty and wake instantaneously upon entry. | Z. Zivkovic, *"Improved Adaptive Gaussian Mixture Model for Background Subtraction"*, IEEE ICPR, vol. 2, pp. 28–31, 2004. |
| **`YCbCr` Color Space & `CLAHE` Local Contrast Equalization** | [`src/preprocessing.py`](src/preprocessing.py) | 1) Noise-limited local contrast enhancement on luminance $Y$ for backlit classrooms.<br>2) Illumination-invariant hand skin segmentation in $(C_b, C_r)$ chrominance space. | • K. Zuiderveld, *"Contrast Limited Adaptive Histogram Equalization"*, Graphics Gems IV, Academic Press, pp. 474–485, 1994.<br>• D. Chai, K. N. Ngan, *"Face Segmentation Using Skin-Color Map in Videophone Applications"*, IEEE TCSVT, 1999. |
| **Pinhole Camera Geometry & 3D Head Pose Estimation** | [`src/geometry_3d.py`](src/geometry_3d.py)<br>[`enroll_app.py`](enroll_app.py) | 1) Metric depth estimation $Z_c$ (cm) from pixel face width to enforce the `40–145 cm` check-in zone.<br>2) 5-landmark *Yaw*, *Pitch*, and *Roll* estimation driving the arrow-guided 5-pose enrollment (*Front, Left, Right, Up, Down*). | R. Hartley, A. Zisserman, *"Multiple View Geometry in Computer Vision"*, 2nd ed., Cambridge University Press, 2004 (Chapter 6: Camera Models). |
| **5-Point Similarity Affine Face Alignment** | [`src/geometry_3d.py`](src/geometry_3d.py) | Eliminates in-plane head tilt and normalizes scale onto canonical `112×112` coordinates matching ArcFace/SFace training geometry (boosting tilted-head accuracy from `34.3%` to `74.3%+`). | J. Deng, J. Guo, N. Xue, S. Zafeiriou, *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition"*, IEEE/CVF CVPR, pp. 4690–4699, 2019. |
| **Time-Adaptive `SORT` (`7-D Kalman Filter` + `Hungarian Method`)** | [`src/tracker.py`](src/tracker.py) | Predicts face bounding-box kinematics across variable $\Delta t$ intervals and performs optimal bipartite association to maintain stable `track_id`s across frames without re-running recognition every frame. | • A. Bewley et al., *"Simple Online and Realtime Tracking"*, IEEE ICIP, pp. 3464–3468, 2016.<br>• R. E. Kalman, *"A New Approach to Linear Filtering and Prediction Problems"*, ASME J. Basic Eng., 1960.<br>• H. W. Kuhn, *"The Hungarian Method for the Assignment Problem"*, Naval Res. Logist. Quart., 1955. |
| **Farnebäck Dense Optical Flow & Rigid-Motion Anti-Spoofing** | [`src/greeting_liveness.py`](src/greeting_liveness.py) | Computes 2-D polynomial-expansion motion fields $(u, v)$ between consecutive frames to recognize hand-wave oscillations while blocking planar phone/photo spoofing attacks. | G. Farnebäck, *"Two-Frame Motion Estimation Based on Polynomial Expansion"*, SCIA, LNCS vol. 2749, pp. 363–370, 2003. |
| **Derivative Sharpness (`Laplacian / Sobel`) & `Top-K` Centroid Fusion** | [`src/quality.py`](src/quality.py)<br>[`src/recognizer.py`](src/recognizer.py) | Quantifies high-frequency edge energy in the central face region to discard motion-blurred frames and fuse the Top-3 sharpest frames into a single L2-normalized centroid embedding. | J. L. Pech-Pacheco et al., *"Diatom Autofocusing in Brightfield Microscopy: A Comparative Study"*, IEEE ICPR, vol. 3, pp. 314–317, 2000. |
| **Fast Library for Approximate Nearest Neighbors (`FLANN KD-Tree`)** | [`src/recognizer.py`](src/recognizer.py) | Indexes unit-norm `128-D` embeddings via randomized KD-Trees exploiting $\|\mathbf{a}-\mathbf{b}\|_2^2 = 2 - 2\cos(\mathbf{a},\mathbf{b})$ for sub-`0.03 ms` lookup at `50,000+` gallery scale. | M. Muja, D. G. Lowe, *"Fast Approximate Nearest Neighbors with Automatic Algorithm Configuration"*, VISAPP, pp. 331–340, 2009. |
| **Histogram of Oriented Gradients (`HOG`)** | [`src/hog_features.py`](src/hog_features.py) | From-scratch `1,764-D` hand-crafted descriptor (`8×8` cells, `9` unsigned orientation bins $[0^\circ, 180^\circ)$, `2×2` L2-Hys block normalization) serving as a classical baseline against SFace on ROC & PR curves. | N. Dalal, B. Triggs, *"Histograms of Oriented Gradients for Human Detection"*, IEEE CVPR, vol. 1, pp. 886–893, 2005. |
| **Quantitative Evaluation & Ablation Study Methodology** | [`benchmarks/run_all_benchmarks.py`](benchmarks/run_all_benchmarks.py) | Evaluates *Hit Rate (Recall)*, *False Alarm Rate (FPR)*, *Precision–Recall*, *F1-Score*, *Balanced Error Rate (BER)*, *ROC-AUC*, and component-wise *Ablation Studies*. | *Computer Vision* Course Framework & *TableSegNet* Experimental Evaluation Methodology — Dr. Nguyen Duc Dung (IOIT - VAST / USTH). |

---

### 3.3. Software Stack & Supporting Libraries

| Technology / Library | Version | Purpose in System | Official Source & License |
| :--- | :---: | :--- | :--- |
| **Python** | `3.10 – 3.15+` | Core language powering the multi-threaded CV pipeline, state machine, FastAPI server, and benchmark suite. | [python.org](https://www.python.org/) — PSF License |
| **OpenCV Contrib (`opencv-contrib-python`)** | `>= 4.9.0` | ONNX DNN inference (`FaceDetectorYN`, `FaceRecognizerSF`), `CascadeClassifier`, `CLAHE`, `MOG2`, `KalmanFilter`, `calcOpticalFlowFarneback`, Affine warping, `flann_Index`, and DirectShow camera I/O. | [opencv.org](https://opencv.org/) / [GitHub](https://github.com/opencv/opencv) — Apache-2.0 |
| **NumPy** | `>= 1.26.0` | Vectorized linear algebra: batch IoU matrices, Cosine Similarity dot products, L2 normalization, HOG bin quantization, and Unicode-safe image I/O on Windows. | [numpy.org](https://numpy.org/) — BSD-3-Clause |
| **SciPy** | `>= 1.11.0` | Exact Hungarian linear sum assignment (`scipy.optimize.linear_sum_assignment`) in `Time-Adaptive SORT`. | [scipy.org](https://scipy.org/) — BSD-3-Clause |
| **Scikit-learn** | `>= 1.4.0` | Computes `roc_curve`, `precision_recall_curve`, `auc`, and supplies the real-human *AT&T Olivetti Faces* dataset for standalone reproducibility benchmarks. | [scikit-learn.org](https://scikit-learn.org/) — BSD-3-Clause |
| **Pillow (`PIL`)** | `>= 10.2.0` | High-DPI Vietnamese Unicode typography rendering (`Segoe UI` / `Arial` / `DejaVuSans`) on `1280×720` OpenCV HUD canvases. | [python-pillow.org](https://python-pillow.org/) — MIT-CMU |
| **FastAPI + Uvicorn + Python-Multipart** | `>= 0.110` / `>= 0.29` | Local ASGI web server hosting the offline management portal, dual MJPEG streams (`/video_feed` & `/enroll_feed`), and bulk Excel/Image/ZIP multipart uploads. | [fastapi.tiangolo.com](https://fastapi.tiangolo.com/) & [uvicorn.org](https://www.uvicorn.org/) — MIT / BSD-3-Clause |
| **Vanilla HTML5 / CSS3 / ES6+ (USTH ERP UI)** | Standard ES6+ | Zero-CDN offline web frontend (`web/index.html`, `web/styles.css`, `web/app.js`) styled after the USTH Academic ERP Portal. | Custom in-house design inspired by USTH branding & [`SmartClass_FaceAttendance`](https://github.com/lebatiep/SmartClass_FaceAttendance) |
| **SQLite3 (`WAL Mode`)** | Python Built-in | Thread-safe embedded relational database (`Write-Ahead Logging`) storing student profiles, `128-D` `float32` pose embeddings, and daily attendance logs. | [sqlite.org](https://www.sqlite.org/) — Public Domain |
| **OpenPyXL** | `>= 3.1.2` | Automatic header-detecting `.xlsx` roster importer and formatted Excel attendance report generator (**PRESENT / ABSENT** color-coded sheets). | [openpyxl.readthedocs.io](https://openpyxl.readthedocs.io/) — MIT |
| **Matplotlib** | `>= 3.8.0` | Publication-grade `300 DPI` scientific plot generation across 4 automated experiments. | [matplotlib.org](https://matplotlib.org/) — PSF / BSD-compatible |
| **PyYAML** | `>= 6.0.1` | Centralized hyperparameter configuration via [`config.yaml`](config.yaml). | [pyyaml.org](https://pyyaml.org/) — MIT |
| **Pytest + Requests** | `>= 8.0.0` | Automated unit & end-to-end integration test suite (10 scenarios covering geometry, anti-spoofing, tracking, SQLite/Excel, and Web APIs). | [pytest.org](https://docs.pytest.org/) — MIT |

---

## 4. Project Structure

```text
Attendance/
├── config.yaml                       # Centralized hyperparameters (Camera, CLAHE, YuNet, Pinhole, Optical Flow, SFace, FLANN)
├── requirements.txt                  # Python package dependencies
├── attendance_app.py                 # Desktop Attendance Kiosk (1280×720 HDMI projector HUD)
├── enroll_app.py                     # 5-pose arrow-guided CLI/Desktop Face Enrollment & Batch Importer
├── web_app.py                        # Offline FastAPI USTH ERP Web Portal (auto-selects free local port 8080)
├── 1_Cai_Dat_Moi_Truong.bat          # One-click Windows setup (.venv + dependencies + ONNX model verification)
├── 2_Thu_Thap_Du_Lieu_Lop.bat        # Quick-launch Desktop 5-pose enrollment tool
├── 3_Chay_Kiosk_Diem_Danh.bat        # Quick-launch Desktop 1280×720 Attendance Kiosk
├── 4_Chay_Web_Dashboard.bat          # Quick-launch Offline USTH ERP Web Portal
├── 5_Chay_Thuc_Nghiem_Bao_Cao.bat    # Quick-launch 4 quantitative benchmarks & 300-DPI plot generator
│
├── web/                              # 100% Offline USTH ERP Frontend (Zero external CDNs)
│   ├── index.html                    # 4-tab layout: Today's Attendance, 5-Pose Enrollment, Student Roster, History & Config
│   ├── styles.css                    # Self-contained USTH Navy/Red ERP stylesheet
│   └── app.js                        # Isolated /video_feed & /enroll_feed controller, photo comparison, bulk import/export
│
├── src/                              # Core Computer Vision & Database Engine
│   ├── camera.py                     # Asynchronous ThreadedCamera & deterministic SyntheticGreetingStream
│   ├── config_loader.py              # YAML configuration loader & path resolution
│   ├── preprocessing.py              # YCbCr-CLAHE normalizer, YCbCr skin segmentation & MOG2 motion gate
│   ├── detector.py                   # Thread-safe unified YuNet ONNX & Haar Cascade detector (+ NMS)
│   ├── geometry_3d.py                # 3D Pinhole depth, 5-point Yaw/Pitch/Roll pose & 112×112 Similarity Affine alignment
│   ├── quality.py                    # Laplacian/Sobel sharpness metrics & Top-K best-frame buffer
│   ├── tracker.py                    # Custom Time-Adaptive SORT (7-D Kalman Filter + Hungarian Assignment)
│   ├── greeting_liveness.py          # Hand-Wave Optical Flow Liveness & Rigid-Motion Anti-Spoofing analyzer
│   ├── hog_features.py               # Custom 1,764-D HOG feature descriptor (L2-Hys)
│   ├── recognizer.py                 # SFace 128-D extractor, L2-Centroid fusion & Brute-Force / FLANN KD-Tree matcher
│   ├── state_machine.py              # Asynchronous pipeline orchestrator, TrackPhase lifecycle & Cooldown manager
│   ├── database.py                   # SQLite3 (WAL Mode) persistence & formatted Excel (.xlsx) / UTF-8-SIG CSV exporter
│   ├── roster.py                     # Smart header-detecting Excel (.xlsx) student roster importer
│   └── ui_renderer.py                # Minimalist 4-corner HUD renderer for Desktop (1280×720) & Web Attendance Viewport
│
├── models/                           # Bundled offline model weights
│   ├── download_models.py            # Fallback downloader & OpenCV DNN integrity verifier
│   ├── face_detection_yunet.onnx
│   ├── face_recognition_sface.onnx
│   └── haarcascade_frontalface_default.xml
│
├── data/                             # Local runtime storage (git-ignored to protect biometric privacy)
│   ├── attendance.db                 # SQLite database
│   ├── enrolled_faces/               # Aligned 112×112 crops, raw frames & meta.json per Student ID
│   ├── snapshots/                    # Check-in evidence snapshots
│   └── exports/                      # Generated Excel (.xlsx) & CSV attendance reports
│
├── benchmarks/                       # Quantitative experiments & scientific figures
│   ├── run_all_benchmarks.py         # Automated 4-experiment benchmark runner
│   ├── BENCHMARK_REPORT.md           # Quantitative metrics report
│   └── plots/                        # 4 publication-ready 300-DPI PNG figures
│
└── tests/
    └── test_attendance_system.py     # 10 automated unit & end-to-end integration tests (Pytest)
```

---

## 5. Installation & Quick Start

### Step 1: One-Time Environment Setup
```bash
git clone https://github.com/lebatiep/Attendance.git
cd Attendance
```
* **Windows One-Click Setup:** Double-click **`1_Cai_Dat_Moi_Truong.bat`** *(creates `.venv`, installs dependencies, and verifies all 3 bundled models in `models/`)*.
* **Manual CLI Setup:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  python models/download_models.py
  ```
* *Hardware Note (MSI GF63 Thin):* If Windows does not detect the integrated webcam, press **`Fn + F6`** to enable the hardware camera switch.

---

### Step 2: Offline USTH ERP Web Portal (Recommended — Full Management & Kiosk Suite)
Double-click **`4_Chay_Web_Dashboard.bat`** (or run `.venv\Scripts\python.exe web_app.py`). The server automatically picks an available localhost port (default **`http://127.0.0.1:8080`**) and opens your browser across 4 streamlined modules:

1. **`Student Roster` (`Danh sách Sinh viên`) — Bulk Import & Biometric Backup:**
   - Click **`+ Bulk Import (Excel / Photos / ZIP)`** to upload an official `.xlsx` student list (`Student ID` & `Full Name`, with a downloadable `.xlsx` template), drag-and-drop short 5-second videos (`<StudentID>.mp4` / `.mov`) or portrait photos (`<StudentID>.jpg`), or restore an offline `.zip` backup bundle.
   - Instant keyword-highlighted Student ID search, accent-insensitive name search, Face ID / Attendance status filtering, inline quick add/edit/bulk-delete, and `.xlsx` / `.zip` export.
2. **`Face Enrollment` (`Thu thập Khuôn mặt`) — 5-Second Video Clip + Asynchronous Background Keyframing:**
   - Uses a dedicated **`/enroll_feed`** camera viewfinder completely isolated from the attendance engine.
   - Simply type the **Student ID (`MSV`)**, verify the automatically displayed **Full Name**, and press **`Enter`** to record a **5-second short video clip** (`clip_5s.mp4`).
   - Immediately after the 5 seconds finish, the input field unlocks and clears for the next student with **zero waiting**, while a background worker thread (`AsyncVideoKeyframeQueue`) scores every frame's **Laplacian sharpness**, filters out motion blur, and applies **Farthest-Point Sampling in `(Yaw, Pitch, Time)` space** to automatically extract and index the **5 sharpest, most pose-diverse keyframes**.
3. **`Today's Attendance` (`Điểm danh Hôm nay`) — Live Kiosk & Photo-Pair Verification:**
   - Students step within `40–145 cm` of the camera (`/video_feed`) and wave to check in.
   - Click any check-in photo pair to compare the **Live Check-in Snapshot** side-by-side against the **Enrolled Reference Portrait** and all 5 enrolled angles, perform 1-click manual check-ins for absent students, or export a color-coded **Excel (`.xlsx`)** report.
4. **`History & Settings` (`Lịch sử & Cấu hình`):** Browse attendance logs from any past session date, re-export historical `.xlsx` / `.csv` sheets, and tune live CV parameters (camera source, SFace Cosine threshold $\theta$, Cooldown window, Pinhole distance bounds, and `MOG2` idle sleep).

---

### Step 3: Desktop HDMI Kiosk (`1280×720`) & CLI Enrollment

* **Import an Excel Roster & Run 5-Second Video Desktop Enrollment:**
  ```powershell
  .venv\Scripts\python.exe enroll_app.py --roster danh_sach_lop_mau.xlsx
  ```
  *(On subsequent runs, double-click **`2_Thu_Thap_Du_Lieu_Lop.bat`**, enter the Student ID, and press `Enter` to record a 5-second clip while keyframes are extracted in the background; or batch-enroll a folder of `.mp4` videos / `.jpg` photos via `python enroll_app.py --import-folder path_to_media`).*

* **Launch the `1280×720` Desktop Attendance Kiosk:**
  Double-click **`3_Chay_Kiosk_Diem_Danh.bat`** (or `.venv\Scripts\python.exe attendance_app.py`).  
  To test against a pre-recorded video or deterministic synthetic stream without a physical webcam:
  ```powershell
  .venv\Scripts\python.exe attendance_app.py --source classroom_video.mp4
  .venv\Scripts\python.exe attendance_app.py --source synthetic --debug
  ```

#### Desktop Kiosk Live Hotkeys

| Key | Action | Technical & Demonstration Purpose |
| :---: | :--- | :--- |
| **`M`** | Toggle **`HAND-WAVE`** $\leftrightarrow$ **`DIRECT GAZE`** | Switch between active optical-flow anti-spoofing and fast turnstile mode (`0.55 s`) |
| **`D`** | Toggle **`DEBUG CV`** Overlay | Visualize `YCbCr` skin masks, `Optical Flow` vectors, `5 Landmarks` & `112×112` aligned crops |
| **`C`** | Toggle **`YCbCr-CLAHE`** | Live A/B comparison of classroom backlight compensation |
| **`H`** | Hot-swap **`YuNet (CNN)`** $\leftrightarrow$ **`Haar Cascade`** | Compare deep anchor-free detection vs. classical Viola-Jones speed & pose robustness |
| **`K`** | Calibrate **`Pinhole`** Focal Length at `70 cm` | Calibrate effective focal length $f_x$ in $Z_c = f_x W / w$ for any webcam lens |
| **`R`** | Hot-reload SQLite DB & `FLANN` Index | Reload newly enrolled students without restarting the Kiosk |
| **`E`** | Export **Excel (`.xlsx`)** & **`.csv`** Report | Save formatted attendance spreadsheets directly into `data/exports/` |
| **`Q` / `ESC`** | Graceful Exit | Safely shut down camera capture and background recognition threads |

---

## 6. Quantitative Benchmarks & Automated Testing

### 6.1. Reproducing Scientific Figures (`300 DPI`)
Double-click **`5_Chay_Thuc_Nghiem_Bao_Cao.bat`** (or run `.venv\Scripts\python.exe benchmarks\run_all_benchmarks.py`). The benchmark suite evaluates enrolled classroom faces (or the real-human *AT&T Olivetti Faces* dataset — 40 subjects $\times$ 10 images) and generates [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) alongside 4 publication-grade `300 DPI` plots:

1. **Experiment 1 — Face Detection (`Viola-Jones Haar Cascade` vs. `YuNet CNN`):**  
   ![Detector Comparison](benchmarks/plots/1_detector_haar_vs_yunet.png)
2. **Experiment 2 — `Hand-crafted HOG` vs. `Deep CNN SFace (128-D)` on ROC & Precision–Recall Curves:**  
   ![ROC PR Curves](benchmarks/plots/2_roc_pr_hog_vs_cnn.png)
3. **Experiment 3 — Component Ablation Study (`Backlight + Head Tilt + Motion Blur`):**  
   ![Ablation Study](benchmarks/plots/3_ablation_study.png)
4. **Experiment 4 — `FLANN KD-Tree` Industrial Scalability (`50` $\to$ `50,000` vectors) & Spoof Rejection Rate:**  
   ![FLANN Scalability](benchmarks/plots/4_flann_industrial_scalability.png)

### 6.2. Running the Automated Test Suite (`Pytest`)
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Executes **10 automated unit and integration tests** in [`tests/test_attendance_system.py`](tests/test_attendance_system.py), verifying `YCbCr-CLAHE` normalization, `3D Pinhole` depth & calibration, `5-Point Affine` alignment, `Laplacian` blur rejection, `Time-Adaptive SORT` multi-person tracking, `Optical Flow` hand-wave liveness & spoof blocking, `HOG / SFace / FLANN` equivalence, `SQLite / Excel` persistence, and `1280×720` Kiosk & Web module integrity.
