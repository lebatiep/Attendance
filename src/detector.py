"""
Bộ Phát hiện Khuôn mặt Thống nhất (Unified Face Detector).
Ánh xạ trực tiếp từ bài giảng Image Object Detection & Segmentation:
1. YuNet (Anchor-free Lightweight CNN + Feature Pyramid + NMS) - Chạy chính thời gian thực.
2. Viola-Jones Haar Cascade (Haar-like Features + Integral Image + AdaBoost Cascade + NMS) - Baseline so sánh.
Tích hợp tự động chọn Backend phần cứng (CUDA trên MSI GF63 nếu có -> CPU tối ưu) và Warm-up 0ms lag.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.config_loader import MODELS_DIR
from src.geometry_3d import FaceDetection


def non_max_suppression_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.35,
) -> List[int]:
    """
    Thuật toán Non-Maximum Suppression (NMS - Slide Object Detection tr.25)
    loại bỏ các khung bao trùng lặp trên cùng một khuôn mặt.
    boxes: (N, 4) dạng [x1, y1, x2, y2]
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(1.0, x2 - x1) * np.maximum(1.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return keep


def select_dnn_backend_target(preference: str = "auto") -> Tuple[int, int, str]:
    """
    Tự động chọn Backend tăng tốc phần cứng khả dụng cho OpenCV DNN:
    - Nếu chạy trên Laptop MSI GF63 có bản OpenCV CUDA -> tự bật CUDA.
    - Ngược lại dùng CPU SIMD (AVX2) ổn định tuyệt đối trên mọi máy Windows.
    """
    pref = preference.lower()
    if pref in ("auto", "cuda"):
        try:
            cuda_devs = cv2.cuda.getCudaEnabledDeviceCount()
            if cuda_devs > 0:
                return cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA, "CUDA"
        except Exception:
            pass
    return cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU, "CPU"


class FaceDetector:
    """Wrapper thống nhất cho YuNet (CNN) và Viola-Jones (Haar Cascade)."""

    def __init__(
        self,
        detector_type: str = "yunet",
        score_threshold: float = 0.75,
        nms_threshold: float = 0.35,
        top_k: int = 50,
        max_dim: int = 480,
        backend_pref: str = "auto",
        models_dir: Path | None = None,
    ) -> None:
        self.detector_type = detector_type.lower()
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.max_dim = max_dim
        self.models_dir = models_dir or MODELS_DIR

        backend_id, target_id, self.device_name = select_dnn_backend_target(backend_pref)
        if self.device_name == "CPU":
            # Giới hạn 4 luồng SIMD tránh nghẽn đồng bộ luồng OpenMP trên mạng CNN siêu nhẹ YuNet (tăng tốc ~8-10 lần!)
            cv2.setNumThreads(min(4, max(1, os.cpu_count() or 4)))
        self._input_size: Tuple[int, int] = (320, 320)
        self._infer_lock = threading.Lock()
        self._yunet = None
        self._haar = None

        if self.detector_type == "yunet":
            onnx_path = self.models_dir / "face_detection_yunet.onnx"
            if not onnx_path.exists():
                from models.download_models import ensure_models

                ensure_models(self.models_dir, verify_load=False)
            self._yunet = cv2.FaceDetectorYN.create(
                model=str(onnx_path),
                config="",
                input_size=self._input_size,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
                backend_id=backend_id,
                target_id=target_id,
            )
            self._warmup()
        elif self.detector_type == "haar":
            xml_path = self.models_dir / "haarcascade_frontalface_default.xml"
            if not xml_path.exists():
                from models.download_models import ensure_models

                ensure_models(self.models_dir, verify_load=False)
            if not hasattr(cv2, "CascadeClassifier"):
                raise RuntimeError("Phiên bản OpenCV hiện tại không hỗ trợ cv2.CascadeClassifier.")
            self._haar = cv2.CascadeClassifier(str(xml_path))
        else:
            raise ValueError(f"detector_type không hợp lệ: {detector_type}")

    def _warmup(self) -> None:
        """Chạy nháp 1 ảnh giả ngay lúc khởi tạo để triệt tiêu độ trễ Cold-Start trên MSI GF63."""
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.detect(dummy)

    def detect(self, bgr_frame: np.ndarray, max_dim: int | None = None) -> List[FaceDetection]:
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        eff_max_dim = self.max_dim if max_dim is None else max_dim
        h, w = bgr_frame.shape[:2]
        scale = 1.0
        work_img = bgr_frame
        if max(h, w) > eff_max_dim:
            scale = eff_max_dim / float(max(h, w))
            work_img = cv2.resize(
                bgr_frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
            )

        wh, ww = work_img.shape[:2]
        inv_scale = 1.0 / scale

        if self.detector_type == "yunet":
            assert self._yunet is not None
            with self._infer_lock:
                if (ww, wh) != self._input_size:
                    self._input_size = (ww, wh)
                    self._yunet.setInputSize(self._input_size)
                _, faces = self._yunet.detect(work_img)
            if faces is None or len(faces) == 0:
                return []

            results: List[FaceDetection] = []
            for row in faces:
                raw_scaled = row.copy().astype(np.float32)
                raw_scaled[:14] *= inv_scale

                x, y, bw, bh = raw_scaled[0], raw_scaled[1], raw_scaled[2], raw_scaled[3]
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(float(w), x + bw)
                y2 = min(float(h), y + bh)
                if (x2 - x1) < 16 or (y2 - y1) < 16:
                    continue

                landmarks = raw_scaled[4:14].reshape(5, 2)
                score = float(raw_scaled[14])
                results.append(
                    FaceDetection(
                        bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                        score=score,
                        landmarks=landmarks,
                        raw_yunet_row=raw_scaled,
                    )
                )
            results.sort(key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]), reverse=True)
            return results

        # --- Nhánh Baseline Viola-Jones Haar Cascade ---
        assert self._haar is not None
        gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects, reject_levels, level_weights = self._haar.detectMultiScale3(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(36, 36),
            outputRejectLevels=True,
        )
        if rects is None or len(rects) == 0:
            return []

        boxes_list = []
        scores_list = []
        for (rx, ry, rw, rh), weight in zip(rects, level_weights):
            x1 = float(rx) * inv_scale
            y1 = float(ry) * inv_scale
            x2 = float(rx + rw) * inv_scale
            y2 = float(ry + rh) * inv_scale
            boxes_list.append([x1, y1, x2, y2])
            conf = float(1.0 / (1.0 + np.exp(-0.5 * float(weight))))
            scores_list.append(conf)

        boxes_arr = np.array(boxes_list, dtype=np.float32)
        scores_arr = np.array(scores_list, dtype=np.float32)
        keep_idx = non_max_suppression_boxes(boxes_arr, scores_arr, self.nms_threshold)

        haar_results: List[FaceDetection] = []
        for idx in keep_idx:
            x1, y1, x2, y2 = boxes_arr[idx]
            bw = x2 - x1
            bh = y2 - y1
            # Nội suy hình học 5 điểm mốc chuẩn cho Haar Cascade (vốn chỉ trả về hộp vuông)
            approx_lmk = np.array(
                [
                    [x1 + 0.31 * bw, y1 + 0.38 * bh],
                    [x1 + 0.69 * bw, y1 + 0.38 * bh],
                    [x1 + 0.50 * bw, y1 + 0.56 * bh],
                    [x1 + 0.35 * bw, y1 + 0.76 * bh],
                    [x1 + 0.65 * bw, y1 + 0.76 * bh],
                ],
                dtype=np.float32,
            )
            haar_results.append(
                FaceDetection(
                    bbox=boxes_arr[idx],
                    score=float(scores_arr[idx]),
                    landmarks=approx_lmk,
                    raw_yunet_row=None,
                )
            )
        return haar_results
