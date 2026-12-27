"""
Module Tiền xử lý Ánh sáng, Phân vùng màu da & Trừ nền đánh thức Camera.
Ánh xạ trực tiếp từ bài giảng:
- Image Formation & Color Spaces (TS. Nguyễn Đức Dũng): Tách độ sáng Y khỏi sắc độ (Cb, Cr)
  để chống biến đổi chiếu sáng (ngược sáng phòng học) + Bài tập Skin Detection (tr.16).
- Object Detection & Segmentation (tr.7-10): Skin Detection & Region Filtering.
- Object Tracking (tr.14): Moving Object Detection - Background Subtraction.
"""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


class IlluminationNormalizer:
    """Chuẩn hóa độ sáng cục bộ trên kênh Y của không gian YCbCr bằng CLAHE."""

    def __init__(self, clip_limit: float = 2.0, grid_size: int = 8) -> None:
        self.clip_limit = clip_limit
        self.grid_size = max(2, int(grid_size))
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=(self.grid_size, self.grid_size)
        )

    def apply(self, bgr_frame: np.ndarray) -> np.ndarray:
        if bgr_frame is None or bgr_frame.size == 0:
            return bgr_frame
        ycrcb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2YCrCb)
        y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
        y_eq = self._clahe.apply(y_chan)
        merged = cv2.merge((y_eq, cr_chan, cb_chan))
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def extract_skin_mask_ycbcr(
    bgr_roi: np.ndarray,
    cb_range: Tuple[int, int] = (77, 127),
    cr_range: Tuple[int, int] = (133, 173),
) -> np.ndarray:
    """
    Tách mặt nạ nhị phân vùng da (bàn tay vẫy chào) trong không gian YCbCr.
    Khử nhiễu Gaussian 5x5 trước để loại bỏ nhiễu hạt màu (Chroma ISO noise) đặc trưng
    của webcam laptop 720p (như MSI GF63) khi phòng học thiếu sáng.
    """
    if bgr_roi is None or bgr_roi.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    smoothed = cv2.GaussianBlur(bgr_roi, (5, 5), 0)
    # Lưu ý OpenCV dùng thứ tự kênh YCrCb: kênh 0 = Y, kênh 1 = Cr, kênh 2 = Cb
    ycrcb = cv2.cvtColor(smoothed, cv2.COLOR_BGR2YCrCb)
    lower = np.array([25, cr_range[0], cb_range[0]], dtype=np.uint8)
    upper = np.array([250, cr_range[1], cb_range[1]], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


class MotionWakeupGate:
    """
    Bộ đánh thức hệ thống dựa trên Background Subtraction (MOG2 - Slide Object Tracking tr.14).
    Giảm tải CPU khi không có ai đứng trước laptop trong thời gian dài.
    """

    def __init__(
        self,
        motion_ratio_thresh: float = 0.008,
        sleep_after_sec: float = 5.0,
    ) -> None:
        self.motion_ratio_thresh = motion_ratio_thresh
        self.sleep_after_sec = sleep_after_sec
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=26, detectShadows=False
        )
        self._last_active_ts = time.perf_counter()
        self.is_sleeping = False
        self.last_motion_ratio = 1.0

    def update(self, bgr_frame: np.ndarray, force_awake: bool = False) -> Tuple[bool, np.ndarray]:
        """
        Trả về (is_awake, small_fg_mask).
        Chạy trên ảnh thu nhỏ 160x90 nên tốn < 0.2 ms CPU.
        """
        small = cv2.resize(bgr_frame, (160, 90), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (5, 5), 0)
        fg_mask = self._subtractor.apply(blurred)
        motion_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
        self.last_motion_ratio = motion_ratio

        now = time.perf_counter()
        if force_awake or motion_ratio >= self.motion_ratio_thresh:
            self._last_active_ts = now
            self.is_sleeping = False
        elif (now - self._last_active_ts) >= self.sleep_after_sec:
            self.is_sleeping = True

        return (not self.is_sleeping), fg_mask
