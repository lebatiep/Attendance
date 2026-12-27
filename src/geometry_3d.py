"""
Hình học 3D Camera Lỗ kim (Pinhole Camera Model) & Căn chỉnh Góc mặt 5 Điểm Mốc (Facial Landmarks).
Ánh xạ trực tiếp từ bài giảng:
- 3D Reconstruction (Slide tr.8): Mô hình Pinhole Camera Z_c = (f_x * W_real) / w_px.
- 3D Reconstruction (Slide tr.23-25): Facial Landmark Detection & Pose-invariant Face Alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

# Tọa độ chuẩn 5 điểm mốc trên khung 112x112 của họ mô hình ArcFace / SFace / MobileFaceNet:
# [mắt bên trái ảnh, mắt bên phải ảnh, đỉnh mũi, mép miệng trái ảnh, mép miệng phải ảnh]
ARCFACE_REF_5PTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class PoseEstimate:
    yaw_asymmetry: float      # 0.0 = nhìn chính diện hoàn toàn; >0.34 = quay ngang mạnh
    yaw_direction: str        # "FRONTAL", "LEFT", "RIGHT"
    roll_deg: float           # Góc nghiêng đầu theo trục Z (độ)
    pitch_ratio: float        # Tỉ lệ dọc mắt->mũi / mắt->miệng (~0.49 là thẳng, nhỏ = ngửa lên, lớn = cúi xuống)
    is_frontal: bool
    frontal_score: float      # Điểm chính diện chuẩn hóa [0.0, 1.0]
    signed_yaw: float = 0.0   # < 0: quay sang trái ảnh (gương), > 0: quay sang phải ảnh (gương)


@dataclass
class FaceDetection:
    bbox: np.ndarray                         # [x1, y1, x2, y2] float32
    score: float                             # Điểm tin cậy phát hiện [0, 1]
    landmarks: np.ndarray                    # (5, 2) float32
    raw_yunet_row: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def width(self) -> float:
        return float(max(1.0, self.bbox[2] - self.bbox[0]))

    @property
    def height(self) -> float:
        return float(max(1.0, self.bbox[3] - self.bbox[1]))

    @property
    def center(self) -> tuple[float, float]:
        return float(0.5 * (self.bbox[0] + self.bbox[2])), float(0.5 * (self.bbox[1] + self.bbox[3]))


def estimate_distance_pinhole_cm(
    face_width_px: float,
    frame_width_px: int,
    base_focal_px: float = 640.0,
    real_face_width_cm: float = 15.0,
    reference_width_px: float = 860.0,
) -> float:
    """
    Ước lượng khoảng cách thực Z_c (cm) từ khuôn mặt đến webcam laptop theo mô hình Pinhole:
        Z_c = (f_eff * W_real) / w_px
    Tự động co giãn tiêu cự hiệu dụng f_eff theo độ phân giải ngang hiện tại của khung hình.
    """
    if face_width_px <= 1.0:
        return 999.0
    f_eff = base_focal_px * (float(frame_width_px) / max(1.0, reference_width_px))
    return float((f_eff * real_face_width_cm) / face_width_px)


def calibrate_focal_length_px(
    face_width_px: float,
    frame_width_px: int,
    known_distance_cm: float = 70.0,
    real_face_width_cm: float = 15.0,
    reference_width_px: float = 860.0,
) -> float:
    """Hiệu chuẩn nhanh tiêu cự f_x khi người dùng đứng ở khoảng cách biết trước (VD: 70 cm)."""
    f_current = (known_distance_cm * face_width_px) / max(1.0, real_face_width_cm)
    return float(f_current * (reference_width_px / max(1.0, float(frame_width_px))))


def estimate_head_pose_5pts(
    landmarks: np.ndarray,
    max_yaw_asymmetry: float = 0.34,
) -> PoseEstimate:
    """
    Ước lượng tư thế đầu 3D xấp xỉ (Yaw, Roll, Pitch) từ hình học 5 điểm mốc khuôn mặt.
    """
    eye_l = landmarks[0]  # Mắt bên trái trên ảnh
    eye_r = landmarks[1]  # Mắt bên phải trên ảnh
    nose = landmarks[2]
    mouth_l = landmarks[3]
    mouth_r = landmarks[4]

    dx_eyes = float(eye_r[0] - eye_l[0])
    dy_eyes = float(eye_r[1] - eye_l[1])
    inter_ocular = max(1.0, math.hypot(dx_eyes, dy_eyes))

    # Góc nghiêng đầu Roll (độ)
    roll_deg = math.degrees(math.atan2(dy_eyes, max(1e-5, dx_eyes)))

    # Độ bất đối xứng ngang Yaw: khoảng cách từ mũi tới 2 mắt
    dist_l = float(np.linalg.norm(nose - eye_l))
    dist_r = float(np.linalg.norm(eye_r - nose))
    signed_yaw = (dist_l - dist_r) / inter_ocular
    yaw_asym = abs(signed_yaw)

    if yaw_asym <= 0.14:
        yaw_dir = "FRONTAL"
    elif signed_yaw > 0:
        # Mũi lệch về phía phải ảnh (trên ảnh đã lật gương nghĩa là người dùng xoay mặt sang phải)
        yaw_dir = "RIGHT"
    else:
        yaw_dir = "LEFT"

    # Tỉ lệ Pitch (ngửa lên / cúi xuống) chiếu dọc theo trục đối xứng mắt -> miệng
    eye_mid = 0.5 * (eye_l + eye_r)
    mouth_mid = 0.5 * (mouth_l + mouth_r)
    v_axis = mouth_mid - eye_mid
    v_len_sq = max(1.0, float(np.dot(v_axis, v_axis)))
    pitch_ratio = float(np.dot(nose - eye_mid, v_axis) / v_len_sq)

    is_frontal = (yaw_asym <= max_yaw_asymmetry) and (abs(roll_deg) <= 28.0) and (0.28 <= pitch_ratio <= 0.75)

    yaw_penalty = min(1.0, yaw_asym / max(0.05, max_yaw_asymmetry))
    roll_penalty = min(1.0, abs(roll_deg) / 35.0)
    frontal_score = float(max(0.0, 1.0 - 0.7 * yaw_penalty - 0.3 * roll_penalty))

    return PoseEstimate(
        yaw_asymmetry=yaw_asym,
        yaw_direction=yaw_dir,
        roll_deg=roll_deg,
        pitch_ratio=pitch_ratio,
        is_frontal=is_frontal,
        frontal_score=frontal_score,
        signed_yaw=signed_yaw,
    )


def align_face_5pts(
    bgr_frame: np.ndarray,
    landmarks: np.ndarray,
    output_size: tuple[int, int] = (112, 112),
) -> np.ndarray:
    """
    Biến đổi Similarity (Affine 4 bậc tự do: Tịnh tiến + Xoay + Co giãn đồng nhất)
    đưa khuôn mặt nghiêng về ảnh chuẩn chính diện 112x112 (Pose-invariant Face Alignment).
    """
    src_pts = landmarks.astype(np.float32)
    dst_pts = ARCFACE_REF_5PTS.copy()
    if output_size != (112, 112):
        dst_pts[:, 0] *= output_size[0] / 112.0
        dst_pts[:, 1] *= output_size[1] / 112.0

    transform, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if transform is None:
        # Fallback cắt hộp bao nếu phép ước lượng suy biến
        x_min = max(0, int(np.min(src_pts[:, 0]) - 20))
        y_min = max(0, int(np.min(src_pts[:, 1]) - 25))
        x_max = min(bgr_frame.shape[1], int(np.max(src_pts[:, 0]) + 20))
        y_max = min(bgr_frame.shape[0], int(np.max(src_pts[:, 1]) + 25))
        crop = bgr_frame[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            return np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)
        return cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)

    aligned = cv2.warpAffine(
        bgr_frame,
        transform,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned
