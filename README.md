# Interactive "Step Up & Greet the Camera" Face Attendance System
### *Interactive Greeting & Active Liveness Face Attendance System*

> **Target setup:** Real-time processing at **over 30 FPS** on an **MSI Gaming GF63 Thin** laptop. The system automatically selects `CUDA` or `CPU SIMD`, adapts when the frame rate drops to `15–30 FPS` in low light, and renders a `1280×720` interface suited to HDMI projectors.

---

## Technical and Academic Features

Instead of using an off-the-shelf library that recognizes everyone in the frame, including people walking past in the background, the system is built as a **6-stage pipeline**:

1. **Motion-triggered wake-up with background subtraction (`MOG2`):** The system goes into standby (CPU usage `< 3%`) when nobody is in front of the camera and wakes up as soon as motion is detected.

2. **Backlight handling in classrooms (`YCbCr + CLAHE`):** The luminance channel $`Y`$ is separated from the chrominance channels $`(C_b, C_r)`$. Local contrast equalization on $`Y`$ preserves facial detail when a person stands against a lamp or window.

3. **Distance gating with the pinhole camera model:** The real distance is estimated as

   ```math
   Z_c = \frac{f_x \cdot W_{\text{real}}}{w_{\text{px}}}
   ```

   Only faces within `40–145 cm` are processed, which excludes students sitting farther away.

4. **Multi-object tracking that adapts to $`\Delta t`$ (`Time-Adaptive SORT`):** A self-implemented **7-state Kalman filter** and **Hungarian algorithm** keep each `track_id` stable, even when two people cross paths or the webcam drops from `30 FPS` to `15 FPS` because the lights are off for a presentation.

5. **Wave greeting detection and active anti-spoofing (`YCbCr Skin Mask + Dense Optical Flow`):**
   - A hand skin mask is extracted around the shoulders and temples. The optical flow field $`(u, v)`$ is used to detect the alternating horizontal motion of a wave.
   - **Blocking proxy attendance with a photo on a phone:** The system compares the hand velocity with the face box velocity. A photo moved as a rigid body satisfies the condition below and triggers a **`SPOOFING BLOCKED`** warning.

     ```math
     \overline{\mathbf{u}}_{\mathrm{hand}}(t) \approx \overline{\mathbf{u}}_{\mathrm{face}}(t)
     ```

6. **Frame selection, alignment and matching (`Laplacian/Sobel`, `5-Point Landmarks`, `SFace 128-D + FLANN KD-Tree`):**
   - Motion-blurred frames are discarded, and tilted faces are aligned to a standard `112×112` crop with a similarity affine transform.
   - The feature vectors of the **3 best frames (Top-3)** are averaged, then searched with **Brute-Force** or **FLANN** (scales to **over 50,000 people** in `< 0.2 ms`).
   - A **cooldown** prevents duplicate records.

---

## Quick Start on the MSI Gaming GF63
*For data collection sessions and demos*

### Step 1: Clone the project and set up the environment
```bash
git clone https://github.com/lebatiep/Attendance.git
cd Attendance
```
* **On Windows:** Run **`1_Cai_Dat_Moi_Truong.bat`**. The script creates `.venv`, installs the dependencies and checks the `YuNet`, `SFace` and `Haar Cascade` models in `models/`.
* **Or use the command line:**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python models/download_models.py
```

---

### Step 2: Import the class list from Excel (once)

The `.xlsx` file needs a header row with **MSV** (student ID) and **Họ và tên** (full name), or two separate columns **Họ đệm** and **Tên**. The **Lớp** (class) column is optional. Upload the file in the web dashboard, or run:

```bash
python enroll_app.py --roster class_list.xlsx --class-name "CV-2026"
```

Students on the list who have not checked in are marked **VẮNG MẶT** (absent) in the report. If student IDs start with 0, format the ID column as *Text*.

---

### Step 3: Collect face data

After the class list is imported, each student only needs to enter their student ID. There are three methods:

* **Method 1 — Capture from the webcam in class (about 5 seconds per person):**
  Run **`2_Thu_Thap_Du_Lieu_Lop.bat`** (or `python enroll_app.py`).
  The webcam stays on. Each student sits about 70 cm from the screen and enters their `MSV`. The system guides the capture of **5 standard poses** (frontal, slightly left, slightly right, natural expression, greeting distance), then saves them to SQLite and `data/enrolled_faces/<MSV>/`.

* **Method 2 — Collect and manage in the web interface (`http://localhost:8000`):**
  Run **`4_Chay_Web_Dashboard.bat`** (or `python web_app.py`), enter the student ID, then capture from the webcam or upload portrait photos.

* **Method 3 — Bulk import from a photo folder (photos collected via Zalo or Google Drive):**
  Put each student's photos in a subfolder named `<MSV>/` (or name each photo `<MSV>.jpg`), then run:
  ```bash
  python enroll_app.py --import-folder path_to_photo_folder
  ```
  For students not on the class list, use `<MSV>_<Full Name>` as the folder or file name.

---

### Step 4: Start the attendance kiosk (`1280×720`)
Run **`3_Chay_Kiosk_Diem_Danh.bat`** or:
```bash
python attendance_app.py
```
To test with a recorded video of a crowded classroom door, or to run in simulation mode without a webcam:
```bash
python attendance_app.py --source path_to_video.mp4
python attendance_app.py --source synthetic --debug
```

#### Keyboard shortcuts for presentations

| Key | Function | Academic relevance |
| :---: | :--- | :--- |
| **`M`** | Switch between **wave greeting** and **quick frontal look** modes | Choose an anti-spoofing kiosk or a rush-hour gate |
| **`D`** | Toggle the **`DEBUG CV`** overlay | Shows the `YCbCr` skin mask, `Optical Flow` vectors, `5 Landmarks` and the `112×112` crop |
| **`C`** | Toggle **`YCbCr-CLAHE`** | A/B comparison of backlight handling (*Color Spaces*) |
| **`H`** | Switch between **`YuNet (CNN)`** and **`Haar Cascade`** | Compare a deep detector with Viola-Jones (*Object Detection*) |
| **`K`** | Calibrate the **pinhole** focal length at `70 cm` | Tune $`Z_c = f_x W / w`$ for each webcam (*3D*) |
| **`R`** | Reload the SQLite database and `FLANN` index | Pick up new students without restarting |
| **`E`** | Export **Excel (`.xlsx`)** and **`.csv`** reports | Vietnamese attendance sheet with color-coded **present / absent**, saved in `data/exports/` |
| **`Q` / `ESC`** | Quit | Safely closes the camera stream and worker thread |

---

### Step 5: Generate report plots (300 DPI) from real class data
After collecting data into `data/enrolled_faces/`, run **`5_Chay_Thuc_Nghiem_Bao_Cao.bat`** (or `python benchmarks/run_all_benchmarks.py`). The system runs four experiments and updates the figures in [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md):

1. **Experiment 1 — Face detection (`Haar Cascade` vs. `YuNet CNN`):**  
   ![Detector Comparison](benchmarks/plots/1_detector_haar_vs_yunet.png)
2. **Experiment 2 — Handcrafted `HOG` vs. `Deep CNN SFace` features, with the threshold $`\theta^*`$ optimized on ROC/PR curves:**  
   ![ROC PR Curves](benchmarks/plots/2_roc_pr_hog_vs_cnn.png)
3. **Experiment 3 — Ablation study (backlight, head tilt, motion blur):**  
   ![Ablation Study](benchmarks/plots/3_ablation_study.png)
4. **Experiment 4 — Scalability of the `FLANN KD-Tree` (from `50` to `50,000` vectors):**  
   ![FLANN Scalability](benchmarks/plots/4_flann_industrial_scalability.png)

---

## Course Topics and Source Code

| Lecture topic | Applied algorithms | Source file |
| :--- | :--- | :--- |
| *Image Formation & Color Spaces* | `YCbCr` color space, `CLAHE` equalization, hand skin filtering | [`src/preprocessing.py`](src/preprocessing.py) |
| *Image Object Detection* | `YuNet` anchor-free CNN, `Viola-Jones Haar Cascade`, `NMS` | [`src/detector.py`](src/detector.py) |
| *3D Reconstruction* | `Pinhole Camera` model ($`Z_c`$), head pose and `5-Point Affine Alignment` | [`src/geometry_3d.py`](src/geometry_3d.py) |
| *Local Features & Matching* | `Laplacian / Sobel` sharpness, `Brute-Force` and `FLANN KD-Tree` matching | [`src/quality.py`](src/quality.py), [`src/recognizer.py`](src/recognizer.py) |
| *Object Tracking* | `Background Subtraction (MOG2)`, `Time-Adaptive SORT (Kalman + Hungarian)`, `Optical Flow` anti-spoofing | [`src/tracker.py`](src/tracker.py), [`src/greeting_liveness.py`](src/greeting_liveness.py) |
| *Image Recognition & TableSegNet* | Handcrafted `HOG` and `SFace CNN 128-D`, `ROC/PR Curve`, `Ablation Study` | [`src/hog_features.py`](src/hog_features.py), [`benchmarks/run_all_benchmarks.py`](benchmarks/run_all_benchmarks.py) |

## Documentation and Testing

* Architecture plan and 5-minute presentation script (in Vietnamese): [`KE_HOACH_DIEM_DANH_CV.md`](KE_HOACH_DIEM_DANH_CV.md).
* Automated `pytest` suite (10 unit and integration tests):
  ```bash
  pytest -v
  ```