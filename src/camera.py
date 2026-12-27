"""
Đọc luồng Camera đa luồng (Asynchronous Latest-Frame Buffer) & Bộ sinh luồng giả lập (Synthetic).
Tối ưu cho Webcam 720p của Laptop MSI Gaming GF63 Thin:
- Mở nhanh trên Windows bằng CAP_DSHOW (fallback sang CAP_ANY/MSMF).
- Đo chính xác thời gian thực dt (giây) giữa các frame để thích ứng khi webcam tự hạ
  từ 30 FPS xuống 15 FPS trong phòng học thiếu sáng (tắt đèn chiếu máy chiếu).
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class SyntheticGreetingStream:
    """
    Luồng video giả lập phục vụ kiểm thử tự động hoặc chạy demo khi máy không cắm webcam.
    Hỗ trợ tạo chuyển động vẫy tay tách biệt khuôn mặt (người thật) hoặc lắc cứng toàn khối (spoof).
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        base_face_img: Optional[np.ndarray] = None,
        spoof_mode: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = max(1, fps)
        self.spoof_mode = spoof_mode
        self.base_face_img = base_face_img
        self._start_t = time.perf_counter()
        self._last_t = self._start_t
        self._frame_idx = 0

    def read(self) -> Tuple[bool, np.ndarray]:
        now = time.perf_counter()
        if self.fps <= 60:
            target_dt = 1.0 / self.fps
            wait = target_dt - (now - self._last_t)
            if wait > 0:
                time.sleep(wait)
            self._last_t = time.perf_counter()
            elapsed = self._last_t - self._start_t
        else:
            # Chế độ mô phỏng nhanh phục vụ Unit Test / Benchmark (mỗi frame tương ứng 1/30s thực tế)
            elapsed = self._frame_idx / 30.0
        self._frame_idx += 1

        canvas = np.full((self.height, self.width, 3), (42, 38, 34), dtype=np.uint8)
        # Vẽ phông nền lớp học nhẹ
        cv2.rectangle(canvas, (80, 60), (self.width - 80, self.height - 100), (58, 54, 48), -1)
        cv2.rectangle(canvas, (80, 60), (self.width - 80, self.height - 100), (90, 85, 75), 2)

        cx = self.width // 2
        cy = int(self.height * 0.46)
        rigid_shift = int(38 * math.sin(elapsed * 9.0)) if self.spoof_mode else 0
        face_cx = cx + rigid_shift

        # Thân áo
        cv2.ellipse(canvas, (face_cx, cy + 230), (145, 130), 0, 180, 360, (95, 70, 45), -1)

        if self.base_face_img is not None:
            fh, fw = self.base_face_img.shape[:2]
            x1 = max(0, face_cx - fw // 2)
            y1 = max(0, cy - fh // 2)
            x2 = min(self.width, x1 + fw)
            y2 = min(self.height, y1 + fh)
            canvas[y1:y2, x1:x2] = self.base_face_img[: y2 - y1, : x2 - x1]
        else:
            # Vẽ khuôn mặt màu da YCbCr chuẩn
            skin_bgr = (142, 172, 218)
            cv2.ellipse(canvas, (face_cx, cy), (88, 112), 0, 0, 360, skin_bgr, -1)
            # Tóc
            cv2.ellipse(canvas, (face_cx, cy - 42), (92, 78), 0, 180, 360, (32, 28, 26), -1)
            # Lông mày + Mắt
            for sign in (-1, 1):
                ex = face_cx + sign * 34
                ey = cy - 16
                cv2.line(canvas, (ex - 16, ey - 16), (ex + 16, ey - 14), (35, 30, 28), 4, cv2.LINE_AA)
                cv2.ellipse(canvas, (ex, ey), (14, 8), 0, 0, 360, (245, 245, 245), -1)
                cv2.circle(canvas, (ex, ey), 6, (35, 28, 22), -1)
                cv2.circle(canvas, (ex - 2, ey - 2), 2, (255, 255, 255), -1)
            # Mũi + Miệng
            cv2.line(canvas, (face_cx, cy - 8), (face_cx - 5, cy + 22), (110, 132, 175), 3, cv2.LINE_AA)
            cv2.ellipse(canvas, (face_cx, cy + 24), (10, 5), 0, 0, 180, (105, 125, 168), 2, cv2.LINE_AA)
            cv2.ellipse(canvas, (face_cx, cy + 52), (26, 11), 0, 10, 170, (95, 92, 178), 4, cv2.LINE_AA)

        # Bàn tay giơ lên vẫy chào bên cạnh mặt
        skin_hand = (138, 168, 214)
        if self.spoof_mode:
            hand_x = face_cx + 165
        else:
            hand_x = cx + 175 + int(42 * math.sin(elapsed * 8.5))
        hand_y = cy - 10 + int(6 * math.cos(elapsed * 8.5))

        cv2.ellipse(canvas, (hand_x, hand_y + 20), (36, 46), 0, 0, 360, skin_hand, -1)
        for idx, offset in enumerate((-22, -10, 3, 16, 28)):
            flen = 34 if idx in (1, 2, 3) else 24
            cv2.line(
                canvas,
                (hand_x + offset, hand_y - 12),
                (hand_x + int(offset * 1.15), hand_y - 12 - flen),
                skin_hand,
                10,
                cv2.LINE_AA,
            )

        return True, canvas

    def release(self) -> None:
        pass


class ThreadedCamera:
    """
    Bộ đọc Camera / Video bất đồng bộ luôn giữ frame mới nhất (zero buffer lag),
    kèm bộ đo dt (giây) và FPS thực tế theo cửa sổ trượt.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        flip_horizontal: bool = True,
        loop_video: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.flip_horizontal = flip_horizontal
        self.loop_video = loop_video

        self.is_live_camera = isinstance(source, int) or (
            isinstance(source, str) and (source.isdigit() or source.startswith("rtsp://"))
        )
        self.is_synthetic = isinstance(source, str) and source.lower().startswith("synthetic")

        self._cap: Optional[Union[cv2.VideoCapture, SyntheticGreetingStream]] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._read_seq: int = -1
        self._frame_ts: float = time.perf_counter()
        self._prev_out_ts: float = time.perf_counter()
        self._fps_ema: float = float(target_fps)
        self._video_fps: float = float(target_fps)
        self._eof = False

    def start(self) -> "ThreadedCamera":
        if self.is_synthetic:
            spoof = "spoof" in str(self.source).lower()
            self._cap = SyntheticGreetingStream(
                width=self.width, height=self.height, fps=self.target_fps, spoof_mode=spoof
            )
        else:
            src: Union[int, str] = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source
            if isinstance(src, int) and os.name == "nt":
                # CAP_DSHOW mở webcam MSI GF63 gần như tức thì trên Windows 10/11
                cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(src)
            else:
                cap = cv2.VideoCapture(src)

            if not cap.isOpened():
                raise RuntimeError(
                    f"Không thể mở nguồn hình ảnh '{self.source}'. "
                    "Kiểm tra kết nối Webcam hoặc dùng '--source synthetic' để chạy thử."
                )

            if self.is_live_camera:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                v_fps = cap.get(cv2.CAP_PROP_FPS)
                if v_fps and 5.0 <= v_fps <= 120.0:
                    self._video_fps = float(v_fps)

            self._cap = cap

        ok, first_frame = self._cap.read()
        if not ok or first_frame is None:
            self.stop()
            raise RuntimeError(f"Không đọc được khung hình đầu tiên từ nguồn '{self.source}'.")

        if self.flip_horizontal and (self.is_live_camera or self.is_synthetic):
            first_frame = cv2.flip(first_frame, 1)

        now = time.perf_counter()
        self._latest_frame = first_frame
        self._latest_seq = 1
        self._frame_ts = now
        self._prev_out_ts = now - (1.0 / max(1.0, self._video_fps))

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        assert self._cap is not None
        frame_interval = 1.0 / max(1.0, self._video_fps)

        while self._running:
            t0 = time.perf_counter()
            ok, frame = self._cap.read()

            if not ok or frame is None:
                if not self.is_live_camera and not self.is_synthetic and isinstance(self._cap, cv2.VideoCapture):
                    if self.loop_video:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self._eof = True
                    self._running = False
                    break
                time.sleep(0.01)
                continue

            if self.flip_horizontal and (self.is_live_camera or self.is_synthetic):
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            with self._lock:
                self._latest_frame = frame
                self._latest_seq += 1
                self._frame_ts = now

            # Nếu đọc từ file video .mp4 thì điều tiết đúng tốc độ thực của video
            if not self.is_live_camera and not self.is_synthetic:
                elapsed = time.perf_counter() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

    def read(self, wait_new: bool = True, timeout: float = 0.25) -> Tuple[bool, Optional[np.ndarray], float, float]:
        """
        Trả về: (ok, frame_bgr, dt_seconds, smoothed_fps)
        """
        deadline = time.perf_counter() + timeout
        while wait_new and self._running:
            with self._lock:
                if self._latest_seq != self._read_seq:
                    break
            if time.perf_counter() >= deadline:
                break
            time.sleep(0.002)

        with self._lock:
            if self._latest_frame is None:
                return False, None, 0.033, self._fps_ema
            if self._eof and self._latest_seq == self._read_seq:
                return False, None, 0.033, self._fps_ema

            frame = self._latest_frame.copy()
            self._read_seq = self._latest_seq
            ts = self._frame_ts

        dt = max(1e-3, min(0.5, ts - self._prev_out_ts))
        self._prev_out_ts = ts
        inst_fps = 1.0 / dt
        self._fps_ema = 0.88 * self._fps_ema + 0.12 * inst_fps
        return True, frame, dt, self._fps_ema

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
