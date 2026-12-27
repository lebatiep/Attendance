"""
Tự cài đặt thuật toán Theo vết Đa đối tượng SORT (Simple Online and Real-time Tracking)
thích ứng thời gian thực Δt (Time-Adaptive Kalman Filter + Hungarian Algorithm).
Ánh xạ trực tiếp bài giảng Object Tracking (TS. Nguyễn Đức Dũng - Slide tr.5-10):
- Mô hình trạng thái chuyển động đều: x = [u, v, s, r, du/dt, dv/dt, ds/dt]^T
- Ghép cặp tối ưu Detection <-> Track bằng Thuật toán Hungarian trên ma trận chi phí (1 - IoU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.geometry_3d import FaceDetection


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Chuyển [x1, y1, x2, y2] -> vector đo lường [u, v, s, r]^T."""
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    u = float(bbox[0]) + 0.5 * w
    v = float(bbox[1]) + 0.5 * h
    s = w * h
    r = w / h
    return np.array([[u], [v], [s], [r]], dtype=np.float32)


def _x_to_bbox(state_x: np.ndarray) -> np.ndarray:
    """Chuyển vector trạng thái [u, v, s, r, ...]^T -> [x1, y1, x2, y2]."""
    u = float(state_x[0, 0])
    v = float(state_x[1, 0])
    s = max(16.0, float(state_x[2, 0]))
    r = max(0.3, min(3.0, float(state_x[3, 0])))
    w = float(np.sqrt(s * r))
    h = max(4.0, s / max(1.0, w))
    return np.array([u - 0.5 * w, v - 0.5 * h, u + 0.5 * w, v + 0.5 * h], dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU vector hóa kích thước (M, N) giữa hai tập hộp bao."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(1.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        1.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(1.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        1.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return (inter / union).astype(np.float32)


@dataclass
class TrackedFace:
    track_id: int
    bbox: np.ndarray
    landmarks: np.ndarray
    score: float
    raw_yunet_row: Optional[np.ndarray]
    hits: int
    age_sec: float
    velocity_xy: Tuple[float, float]


class KalmanFaceTrack:
    """Bộ lọc Kalman 7 chiều cho một đối tượng khuôn mặt."""

    def __init__(self, track_id: int, det: FaceDetection) -> None:
        self.track_id = track_id
        self.kf = cv2.KalmanFilter(7, 4, 0, cv2.CV_32F)

        # Ma trận đo lường H (4x7)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ],
            dtype=np.float32,
        )

        # Hiệp phương sai nhiễu đo lường R & nhiễu quá trình Q
        self.kf.measurementNoiseCov = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float32)
        self.kf.processNoiseCov = np.diag([1.0, 1.0, 1.0, 1e-3, 4.0, 4.0, 2.0]).astype(np.float32)
        self.kf.errorCovPost = np.diag([10.0, 10.0, 10.0, 10.0, 500.0, 500.0, 500.0]).astype(
            np.float32
        )

        z0 = _bbox_to_z(det.bbox)
        self.kf.statePost = np.zeros((7, 1), dtype=np.float32)
        self.kf.statePost[:4] = z0

        self.landmarks = det.landmarks.copy()
        self.score = det.score
        self.raw_yunet_row = det.raw_yunet_row.copy() if det.raw_yunet_row is not None else None

        self.hits = 1
        self.hit_streak = 1
        self.age_sec = 0.0
        self.time_since_update_sec = 0.0

    def _set_dt(self, dt: float) -> None:
        dt_clamped = float(max(0.005, min(0.25, dt)))
        F = np.eye(7, dtype=np.float32)
        F[0, 4] = dt_clamped
        F[1, 5] = dt_clamped
        F[2, 6] = dt_clamped
        self.kf.transitionMatrix = F

    def predict(self, dt: float) -> np.ndarray:
        self._set_dt(dt)
        if (self.kf.statePost[6, 0] + self.kf.statePost[2, 0]) <= 0:
            self.kf.statePost[6, 0] = 0.0
        pred = self.kf.predict()
        self.age_sec += dt
        self.time_since_update_sec += dt
        if self.time_since_update_sec > 0.08:
            self.hit_streak = 0
        return _x_to_bbox(pred)

    def update(self, det: FaceDetection) -> None:
        self.time_since_update_sec = 0.0
        self.hits += 1
        self.hit_streak += 1
        self.kf.correct(_bbox_to_z(det.bbox))
        # Làm mượt nhẹ 5 điểm mốc nhưng vẫn ưu tiên vị trí mới để căn chỉnh Affine chính xác
        self.landmarks = 0.2 * self.landmarks + 0.8 * det.landmarks
        self.score = det.score
        self.raw_yunet_row = det.raw_yunet_row.copy() if det.raw_yunet_row is not None else None

    def current_bbox(self) -> np.ndarray:
        return _x_to_bbox(self.kf.statePost)

    def velocity(self) -> Tuple[float, float]:
        return float(self.kf.statePost[4, 0]), float(self.kf.statePost[5, 0])


class SORTTracker:
    """
    Quản lý danh sách Track đa đối tượng thời gian thực bằng Kalman Filter + Hungarian Assignment.
    """

    def __init__(
        self,
        max_age_sec: float = 0.75,
        min_hits: int = 2,
        iou_threshold: float = 0.25,
    ) -> None:
        self.max_age_sec = max_age_sec
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[KalmanFaceTrack] = []
        self._next_id = 1
        self._frame_count = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._frame_count = 0

    def update(self, detections: List[FaceDetection], dt: float = 0.033) -> List[TrackedFace]:
        self._frame_count += 1

        # 1. Bước Dự đoán (Predict) trên toàn bộ Track hiện có
        pred_boxes = []
        valid_tracks: List[KalmanFaceTrack] = []
        for trk in self.tracks:
            pbox = trk.predict(dt)
            if not np.any(np.isnan(pbox)):
                pred_boxes.append(pbox)
                valid_tracks.append(trk)
        self.tracks = valid_tracks

        # 2. Bước Liên kết Dữ liệu (Data Association) bằng Thuật toán Hungarian
        matched_pairs: List[Tuple[int, int]] = []
        unmatched_dets = list(range(len(detections)))

        if len(self.tracks) > 0 and len(detections) > 0:
            trk_arr = np.array(pred_boxes, dtype=np.float32)
            det_arr = np.array([d.bbox for d in detections], dtype=np.float32)
            iou_mat = compute_iou_matrix(trk_arr, det_arr)

            # Ma trận chi phí C = 1 - IoU
            cost_matrix = 1.0 - iou_mat
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            matched_det_set = set()
            for r, c in zip(row_ind, col_ind):
                if iou_mat[r, c] >= self.iou_threshold:
                    matched_pairs.append((int(r), int(c)))
                    matched_det_set.add(int(c))
                else:
                    # Fallback khoảng cách tâm gần khi FPS tụt xuống 15 FPS lúc người bước nhanh
                    tc = 0.5 * (trk_arr[r, :2] + trk_arr[r, 2:])
                    dc = 0.5 * (det_arr[c, :2] + det_arr[c, 2:])
                    tw = max(20.0, float(trk_arr[r, 2] - trk_arr[r, 0]))
                    if float(np.linalg.norm(tc - dc)) <= 0.65 * tw:
                        matched_pairs.append((int(r), int(c)))
                        matched_det_set.add(int(c))

            unmatched_dets = [d_idx for d_idx in range(len(detections)) if d_idx not in matched_det_set]

        # 3. Cập nhật Track khớp (Correct)
        for trk_idx, det_idx in matched_pairs:
            self.tracks[trk_idx].update(detections[det_idx])

        # 4. Tạo Track mới cho khuôn mặt mới xuất hiện
        for det_idx in unmatched_dets:
            new_trk = KalmanFaceTrack(self._next_id, detections[det_idx])
            self._next_id += 1
            self.tracks.append(new_trk)

        # 5. Lọc xóa các Track đã biến mất quá max_age_sec & Xuất danh sách Track hợp lệ
        active_outputs: List[TrackedFace] = []
        alive_tracks: List[KalmanFaceTrack] = []
        for trk in self.tracks:
            if trk.time_since_update_sec <= self.max_age_sec:
                alive_tracks.append(trk)
                is_confirmed = (trk.hits >= self.min_hits) or (self._frame_count <= self.min_hits)
                if is_confirmed and trk.time_since_update_sec <= 0.12:
                    active_outputs.append(
                        TrackedFace(
                            track_id=trk.track_id,
                            bbox=trk.current_bbox(),
                            landmarks=trk.landmarks.copy(),
                            score=trk.score,
                            raw_yunet_row=trk.raw_yunet_row,
                            hits=trk.hits,
                            age_sec=trk.age_sec,
                            velocity_xy=trk.velocity(),
                        )
                    )
        self.tracks = alive_tracks
        return active_outputs
