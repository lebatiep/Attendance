"""
Đánh giá chất lượng khung hình khuôn mặt (Độ sắc nét Sobel/Laplacian + Góc mặt)
và Bộ đệm chọn Top-K khung hình tốt nhất cho từng Track.
Ánh xạ bài giảng:
- Local Features & Object Matching (Slide tr.2): Toán tử đạo hàm Sobel / Gradient.
- Image Recognition: Chọn lọc mẫu đầu vào chất lượng cao để giảm nhiễu phân lớp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from src.geometry_3d import PoseEstimate


@dataclass
class FaceSample:
    aligned_bgr: np.ndarray       # Ảnh khuôn mặt 112x112 đã căn chỉnh Affine
    quality_score: float          # Điểm tổng hợp Q trong [0, 1]
    sharpness_var: float          # Phương sai Laplacian
    frontal_score: float          # Điểm chính diện từ 5 Landmarks
    timestamp: float


def compute_sharpness_metrics(aligned_face_bgr: np.ndarray) -> tuple[float, float]:
    """
    Tính độ sắc nét trên ảnh khuôn mặt đã chuẩn hóa kích thước 112x112:
    1. Phương sai toán tử Laplacian Var(∇²I) - cực nhạy với nhòe chuyển động (Motion Blur).
    2. Năng lượng Gradient Sobel trung bình E(|Gx| + |Gy|).
    """
    if aligned_face_bgr is None or aligned_face_bgr.size == 0:
        return 0.0, 0.0

    gray = cv2.cvtColor(aligned_face_bgr, cv2.COLOR_BGR2GRAY)
    # Chỉ đo vùng trung tâm mặt (mắt - mũi - miệng) [16:96, 16:96] để không bị nhiễu bởi phông nền
    h, w = gray.shape[:2]
    roi = gray[int(h * 0.14) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
    if roi.size == 0:
        roi = gray

    lap_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    sobel_energy = float(np.mean(np.hypot(gx, gy)))
    return lap_var, sobel_energy


def evaluate_face_quality(
    aligned_face_bgr: np.ndarray,
    pose: PoseEstimate,
    face_width_px: float,
    min_laplacian_var: float = 32.0,
) -> tuple[bool, float, float]:
    """
    Trả về (is_acceptable, quality_score, laplacian_var).
    Hàm điểm tổng hợp: Q = 0.45 * S_sharp + 0.40 * S_frontal + 0.15 * S_size
    """
    lap_var, _ = compute_sharpness_metrics(aligned_face_bgr)
    if lap_var < min_laplacian_var or not pose.is_frontal:
        sharp_norm = min(1.0, lap_var / max(1.0, min_laplacian_var * 3.5))
        q = 0.45 * sharp_norm + 0.40 * pose.frontal_score
        return False, float(q), lap_var

    sharp_score = min(1.0, lap_var / max(40.0, min_laplacian_var * 4.0))
    size_score = min(1.0, face_width_px / 180.0)
    quality = 0.45 * sharp_score + 0.40 * pose.frontal_score + 0.15 * size_score
    return True, float(quality), lap_var


class TopKFaceBuffer:
    """Giữ tối đa K mẫu khuôn mặt có điểm chất lượng Q cao nhất cho mỗi track_id."""

    def __init__(self, k: int = 3) -> None:
        self.k = max(1, k)
        self.samples: List[FaceSample] = []

    def add(self, sample: FaceSample) -> None:
        self.samples.append(sample)
        self.samples.sort(key=lambda s: s.quality_score, reverse=True)
        if len(self.samples) > self.k:
            self.samples = self.samples[: self.k]

    def clear(self) -> None:
        self.samples.clear()

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def best(self) -> FaceSample | None:
        return self.samples[0] if self.samples else None
