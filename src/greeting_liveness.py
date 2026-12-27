"""
Bộ Nhận diện Cử chỉ "Chào Camera" & Chống Giả mạo Chủ động (Active Liveness / Anti-Spoofing).
Ánh xạ trực tiếp 2 bài giảng của TS. Nguyễn Đức Dũng:
1. Image Formation & Color Spaces (tr.16) + Object Detection (tr.7-10):
   Phân vùng màu da bàn tay trong không gian YCbCr.
2. Object Tracking (tr.11-12):
   Phương trình dòng quang học (Optical Flow): (dI/dx)*u + (dI/dy)*v + dI/dt = 0.
   Phát hiện dao động ngang u(t) đảo chiều trái <-> phải của bàn tay vẫy chào, đồng thời
   đối chứng với vận tốc vùng mặt u_face(t) để chặn hành vi cầm điện thoại lắc ảnh giả mạo!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from src.geometry_3d import PoseEstimate
from src.preprocessing import extract_skin_mask_ycbcr


@dataclass
class GreetingDebugInfo:
    roi_rect: Tuple[int, int, int, int]           # (rx1, ry1, rx2, ry2) trên ảnh gốc
    skin_mask_small: Optional[np.ndarray] = None  # Mặt nạ da YCbCr thu nhỏ
    flow_small: Optional[np.ndarray] = None       # Trường vector (u, v) thu nhỏ
    u_hand: float = 0.0
    u_face: float = 0.0
    skin_ratio: float = 0.0
    direction_flips: int = 0


@dataclass
class GreetingResult:
    is_verified: bool
    is_spoof: bool
    progress: float                               # [0.0 -> 1.0] để vẽ thanh tiến trình chào
    mode: str                                     # "HAND_WAVE" hoặc "DIRECT_GAZE"
    status_text: str
    debug: Optional[GreetingDebugInfo] = None


@dataclass
class _TrackWaveHistory:
    prev_gray_small: Optional[np.ndarray] = None
    prev_face_cx: Optional[float] = None
    samples: Deque[Tuple[float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=90)
    )  # (timestamp, u_hand, u_face_total, skin_ratio)
    gaze_accum_sec: float = 0.0
    last_seen_ts: float = 0.0


def _count_oscillation_flips(values: np.ndarray, thresh: float) -> int:
    """Đếm số lần đổi dấu vượt ngưỡng (+thresh <-> -thresh) của vận tốc ngang u(t)."""
    last_sign = 0
    flips = 0
    for val in values:
        if val >= thresh:
            cur_sign = 1
        elif val <= -thresh:
            cur_sign = -1
        else:
            continue
        if last_sign != 0 and cur_sign != last_sign:
            flips += 1
        last_sign = cur_sign
    return flips


class GreetingLivenessAnalyzer:
    """
    Phân tích hành động chào camera theo từng track_id, hỗ trợ chuyển đổi nóng giữa:
    - HAND_WAVE: Giơ bàn tay vẫy chào (YCbCr Skin + Dense Optical Flow + Rigid Spoof Rejection).
    - DIRECT_GAZE: Bước tới nhìn thẳng ổn định (nhanh cho cổng công nghiệp / giờ cao điểm).
    """

    def __init__(
        self,
        mode: str = "HAND_WAVE",
        window_duration_sec: float = 1.35,
        skin_cb_range: Tuple[int, int] = (77, 127),
        skin_cr_range: Tuple[int, int] = (133, 173),
        min_skin_area_ratio: float = 0.08,
        wave_speed_thresh: float = 1.65,
        min_direction_flips: int = 2,
        anti_spoof_ratio: float = 2.2,
        max_rigid_face_motion: float = 3.2,
        gaze_hold_sec: float = 0.55,
    ) -> None:
        self.mode = mode.upper()
        self.window_duration_sec = window_duration_sec
        self.skin_cb_range = skin_cb_range
        self.skin_cr_range = skin_cr_range
        self.min_skin_area_ratio = min_skin_area_ratio
        self.wave_speed_thresh = wave_speed_thresh
        self.min_direction_flips = min_direction_flips
        self.anti_spoof_ratio = anti_spoof_ratio
        self.max_rigid_face_motion = max_rigid_face_motion
        self.gaze_hold_sec = gaze_hold_sec

        self._histories: Dict[int, _TrackWaveHistory] = {}

    def toggle_mode(self) -> str:
        self.mode = "DIRECT_GAZE" if self.mode == "HAND_WAVE" else "HAND_WAVE"
        self._histories.clear()
        return self.mode

    def reset_track(self, track_id: int) -> None:
        self._histories.pop(track_id, None)

    def cleanup_stale(self, now_ts: float, max_idle_sec: float = 3.0) -> None:
        stale = [
            tid for tid, h in self._histories.items() if (now_ts - h.last_seen_ts) > max_idle_sec
        ]
        for tid in stale:
            self._histories.pop(tid, None)

    def analyze(
        self,
        track_id: int,
        bgr_frame: np.ndarray,
        face_bbox: np.ndarray,
        pose: PoseEstimate,
        now_ts: float,
        dt: float,
    ) -> GreetingResult:
        hist = self._histories.get(track_id)
        if hist is None:
            hist = _TrackWaveHistory(last_seen_ts=now_ts)
            self._histories[track_id] = hist
        hist.last_seen_ts = now_ts

        h_img, w_img = bgr_frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in face_bbox]
        fw = max(20.0, x2 - x1)
        fh = max(20.0, y2 - y1)

        # Vùng quan sát mở rộng hai bên vai - thái dương để bắt bàn tay giơ lên chào
        rx1 = max(0, int(x1 - 1.65 * fw))
        rx2 = min(w_img, int(x2 + 1.65 * fw))
        ry1 = max(0, int(y1 - 0.35 * fh))
        ry2 = min(h_img, int(y2 + 0.85 * fh))

        roi_bgr = bgr_frame[ry1:ry2, rx1:rx2]
        if roi_bgr.size == 0 or (rx2 - rx1) < 32 or (ry2 - ry1) < 32:
            return GreetingResult(False, False, 0.0, self.mode, "Di chuyen vao giua khung hinh")

        # Thu nhỏ ROI về chiều ngang cố định 220px để Optical Flow chạy ổn định < 1.2 ms
        target_w = 220
        scale_x = target_w / float(rx2 - rx1)
        target_h = max(40, int((ry2 - ry1) * scale_x))
        scale_y = target_h / float(ry2 - ry1)

        roi_small = cv2.resize(roi_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)

        # Tọa độ vùng mặt-cổ bên trong ROI thu nhỏ (để tách riêng chuyển động mặt vs. bàn tay)
        fx1_s = max(0, int((x1 - 0.14 * fw - rx1) * scale_x))
        fx2_s = min(target_w, int((x2 + 0.14 * fw - rx1) * scale_x))
        fy1_s = max(0, int((y1 - 0.15 * fh - ry1) * scale_y))
        fy2_s = min(target_h, int((y2 + 0.45 * fh - ry1) * scale_y))

        skin_mask = extract_skin_mask_ycbcr(roi_small, self.skin_cb_range, self.skin_cr_range)
        # Xóa vùng da mặt-cổ khỏi mặt nạ tìm bàn tay
        hand_skin_mask = skin_mask.copy()
        hand_skin_mask[fy1_s:fy2_s, fx1_s:fx2_s] = 0

        face_area_s = max(1.0, float((fx2_s - fx1_s) * max(1, int(fh * scale_y))))
        skin_ratio = float(np.count_nonzero(hand_skin_mask)) / face_area_s

        u_hand = 0.0
        u_face_flow = 0.0
        flow: Optional[np.ndarray] = None

        # Vận tốc ngang của chính tâm khung mặt trên hệ tọa độ ảnh gốc (quy đổi về tỉ lệ ROI thu nhỏ)
        # Bắt chính xác trường hợp cầm điện thoại lắc qua lại làm hộp Face Detection chạy theo!
        face_cx = 0.5 * (x1 + x2)
        u_box_scaled = 0.0
        if hist.prev_face_cx is not None:
            u_box_scaled = float((face_cx - hist.prev_face_cx) * scale_x)
        hist.prev_face_cx = face_cx

        if hist.prev_gray_small is not None and hist.prev_gray_small.shape == gray_small.shape:
            flow = cv2.calcOpticalFlowFarneback(
                hist.prev_gray_small,
                gray_small,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=13,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            u_flow = flow[..., 0]

            # Vận tốc ngang của mặt trên các điểm có biến thiên Gradient (tránh suy giảm do vùng má trơn dI/dx=0)
            face_u_patch = u_flow[fy1_s:fy2_s, fx1_s:fx2_s]
            if face_u_patch.size > 0:
                active_face = np.abs(face_u_patch) > 0.35
                if np.count_nonzero(active_face) >= max(12, int(0.06 * face_u_patch.size)):
                    u_face_flow = float(np.mean(face_u_patch[active_face]))
                else:
                    u_face_flow = float(np.mean(face_u_patch))

            # Vận tốc ngang của vùng da bàn tay đang chuyển động
            moving_hand_mask = (hand_skin_mask > 0) & (np.abs(u_flow) > 0.45)
            if np.count_nonzero(moving_hand_mask) >= 18:
                u_hand = float(np.mean(u_flow[moving_hand_mask]))

        # Kết hợp chuyển động hộp mặt trên khung hình thế giới + dòng quang học nội vùng mặt
        u_face = u_box_scaled if abs(u_box_scaled) > abs(u_face_flow) else u_face_flow

        hist.prev_gray_small = gray_small
        hist.samples.append((now_ts, u_hand, u_face, skin_ratio))

        # Cắt cửa sổ thời gian trượt thích ứng mọi FPS (15-30 FPS)
        while hist.samples and (now_ts - hist.samples[0][0]) > self.window_duration_sec:
            hist.samples.popleft()

        arr = np.array(hist.samples, dtype=np.float32)
        u_hand_seq = arr[:, 1]
        u_face_seq = arr[:, 2]
        max_skin_ratio = float(np.max(arr[:, 3])) if len(arr) > 0 else 0.0

        rms_hand = float(np.sqrt(np.mean(u_hand_seq**2))) if len(u_hand_seq) > 0 else 0.0
        rms_face = float(np.sqrt(np.mean(u_face_seq**2))) if len(u_face_seq) > 0 else 0.0
        hand_flips = _count_oscillation_flips(u_hand_seq, self.wave_speed_thresh)
        face_flips = _count_oscillation_flips(u_face_seq, max(1.15, self.max_rigid_face_motion * 0.45))

        debug_info = GreetingDebugInfo(
            roi_rect=(rx1, ry1, rx2, ry2),
            skin_mask_small=hand_skin_mask,
            flow_small=flow,
            u_hand=u_hand,
            u_face=u_face,
            skin_ratio=skin_ratio,
            direction_flips=hand_flips,
        )

        # --- KIỂM TRA CHỐNG GIẢ MẠO (Lắc ảnh trên điện thoại tạo chuyển động cứng toàn khối) ---
        spoof_face_thresh = max(1.35, self.max_rigid_face_motion * 0.55)
        if face_flips >= 2 and rms_face >= spoof_face_thresh:
            if rms_hand < self.anti_spoof_ratio * rms_face:
                hist.gaze_accum_sec = 0.0
                return GreetingResult(
                    is_verified=False,
                    is_spoof=True,
                    progress=0.0,
                    mode=self.mode,
                    status_text="CANH BAO GIA MAO: Chuyen dong cung toan khoi!",
                    debug=debug_info,
                )

        # --- CHẾ ĐỘ 2: DIRECT_GAZE (Bước tới nhìn thẳng nhanh) ---
        if self.mode == "DIRECT_GAZE":
            if pose.is_frontal and rms_face < self.max_rigid_face_motion:
                hist.gaze_accum_sec += dt
            else:
                hist.gaze_accum_sec = max(0.0, hist.gaze_accum_sec - 0.5 * dt)

            prog = min(1.0, hist.gaze_accum_sec / max(0.15, self.gaze_hold_sec))
            verified = prog >= 1.0
            msg = "Xac nhan thanh cong!" if verified else "Nhin thang vao camera..."
            return GreetingResult(
                is_verified=verified,
                is_spoof=False,
                progress=float(prog),
                mode=self.mode,
                status_text=msg,
                debug=debug_info,
            )

        # --- CHẾ ĐỘ 1: HAND_WAVE (Giơ bàn tay vẫy chào) ---
        has_hand_skin = max_skin_ratio >= self.min_skin_area_ratio
        independent_motion = rms_hand >= self.anti_spoof_ratio * max(0.35, rms_face)

        if not has_hand_skin:
            prog = 0.10 if pose.is_frontal else 0.0
            msg = "Gio tay vay chao camera de diem danh"
        else:
            flip_prog = min(1.0, hand_flips / float(max(1, self.min_direction_flips)))
            prog = 0.25 + 0.75 * flip_prog
            msg = f"Dang bat cu chi vay tay ({hand_flips}/{self.min_direction_flips})..."

        verified = (
            has_hand_skin
            and (hand_flips >= self.min_direction_flips)
            and independent_motion
            and (rms_face < self.max_rigid_face_motion)
        )
        if verified:
            prog = 1.0
            msg = "Da nhan cu chi chao hop le!"

        return GreetingResult(
            is_verified=verified,
            is_spoof=False,
            progress=float(min(1.0, prog)),
            mode=self.mode,
            status_text=msg,
            debug=debug_info,
        )
