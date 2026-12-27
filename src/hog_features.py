"""
Trích xuất đặc trưng thủ công HOG (Histogram of Oriented Gradients) theo đúng công thức toán học
trong bài giảng Image Recognition (TS. Nguyễn Đức Dũng - Slide tr.27-35):
1. Đạo hàm Gradient [g_x, g_y] bằng bộ lọc [-1, 0, 1].
2. Biên độ Mag = sqrt(g_x^2 + g_y^2) và Góc vô hướng Ang = arctan2(|g_y|, |g_x|) trong [0, 180°).
3. Lượng tử hóa hướng (Discrete Direction Sampling) vào lưới Cell 8x8 x 9 bins (nội suy tuyến tính).
4. Chuẩn hóa theo Block 2x2 cells (L2-Hys) & Nối ghép vector (Concatenation).
Dùng làm Baseline Feature Engineering đối chiếu trực tiếp với Deep CNN (SFace) trong báo cáo!
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_hog_descriptor(
    face_bgr_or_gray: np.ndarray,
    resize_wh: tuple[int, int] = (64, 64),
    cell_size: int = 8,
    num_bins: int = 9,
) -> np.ndarray:
    """
    Trích xuất vector đặc trưng HOG chuẩn hóa L2 từ ảnh khuôn mặt.
    Với ảnh 64x64, cell 8x8 (8x8 cells) -> 7x7 blocks * (2*2*9) = 1.764 chiều.
    """
    if face_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(face_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_bgr_or_gray

    img = cv2.resize(gray, resize_wh, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # 1. Tính Gradient [gx, gy]
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)

    # 2. Biên độ & Góc hướng không dấu [0, 180)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    h, w = img.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    bin_width = 180.0 / float(num_bins)

    # 3. Nội suy tuyến tính vào từng bin của mỗi Cell
    h_crop = n_cells_y * cell_size
    w_crop = n_cells_x * cell_size
    mag = mag[:h_crop, :w_crop]
    ang = ang[:h_crop, :w_crop]

    scaled_ang = ang / bin_width
    bin0 = np.floor(scaled_ang).astype(np.int32) % num_bins
    bin1 = (bin0 + 1) % num_bins
    w1 = scaled_ang - np.floor(scaled_ang)
    w0 = 1.0 - w1

    cell_hists = np.zeros((n_cells_y, n_cells_x, num_bins), dtype=np.float32)
    mag_cells = mag.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    b0_cells = bin0.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    b1_cells = bin1.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    w0_cells = w0.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
    w1_cells = w1.reshape(n_cells_y, cell_size, n_cells_x, cell_size)

    for b in range(num_bins):
        vote0 = np.sum(mag_cells * w0_cells * (b0_cells == b), axis=(1, 3))
        vote1 = np.sum(mag_cells * w1_cells * (b1_cells == b), axis=(1, 3))
        cell_hists[:, :, b] = vote0 + vote1

    # 4. Chuẩn hóa Block 2x2 cells (L2-Hys) & Concatenation
    blocks = []
    eps = 1e-5
    for cy in range(n_cells_y - 1):
        for cx in range(n_cells_x - 1):
            blk = cell_hists[cy : cy + 2, cx : cx + 2, :].ravel()
            norm = float(np.sqrt(np.dot(blk, blk) + eps))
            blk = np.minimum(blk / norm, 0.2)
            norm2 = float(np.sqrt(np.dot(blk, blk) + eps))
            blocks.append(blk / norm2)

    feat = np.concatenate(blocks).astype(np.float32)
    total_norm = float(np.linalg.norm(feat))
    if total_norm > 1e-6:
        feat /= total_norm
    return feat
