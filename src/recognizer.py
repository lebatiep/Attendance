"""
Module Trích xuất Vector Đặc trưng Khuôn mặt CNN (SFace 128-D) & Đối sánh Danh tính:
- Brute-Force Vectorized Cosine Similarity (cho lớp học < 200 mẫu).
- FLANN Approximate Nearest Neighbors KD-Tree (Slide Local Features tr.1-2, cho quy mô công nghiệp 10.000+ mẫu).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from src.config_loader import MODELS_DIR
from src.detector import select_dnn_backend_target

FLANN_INDEX_KDTREE = 1


@dataclass
class MatchCandidate:
    is_matched: bool
    student_id: Optional[str]
    full_name: str
    class_name: str
    cosine_score: float
    matcher_used: str


@dataclass
class EnrolledVectorRecord:
    student_id: str
    full_name: str
    class_name: str
    pose_tag: str
    embedding: np.ndarray  # (128,) float32 L2-normalized


class FaceRecognizerEngine:
    """
    Trích xuất vector đặc trưng chuẩn hóa L2 bằng mạng CNN nhẹ SFace (OpenCV Zoo)
    và quản lý chỉ mục tìm kiếm Brute-Force / FLANN an toàn đa luồng.
    """

    def __init__(
        self,
        cosine_threshold: float = 0.38,
        matcher_type: str = "auto",
        flann_trees: int = 4,
        flann_checks: int = 32,
        backend_pref: str = "auto",
        models_dir: Path | None = None,
    ) -> None:
        self.cosine_threshold = cosine_threshold
        self.matcher_type = matcher_type.lower()
        self.flann_trees = flann_trees
        self.flann_checks = flann_checks
        self.models_dir = models_dir or MODELS_DIR

        backend_id, target_id, self.device_name = select_dnn_backend_target(backend_pref)
        onnx_path = self.models_dir / "face_recognition_sface.onnx"
        if not onnx_path.exists():
            from models.download_models import ensure_models

            ensure_models(self.models_dir, verify_load=False)

        self._sface = cv2.FaceRecognizerSF.create(
            model=str(onnx_path),
            config="",
            backend_id=backend_id,
            target_id=target_id,
        )
        self._infer_lock = threading.Lock()
        self._index_lock = threading.RLock()

        self._records: List[EnrolledVectorRecord] = []
        self._matrix: Optional[np.ndarray] = None
        self._flann: Optional[cv2.flann_Index] = None

        # Warm-up 1 lượt chạy giả ngay khi mở ứng dụng để triệt tiêu độ trễ lần đầu trên MSI GF63
        dummy = np.zeros((112, 112, 3), dtype=np.uint8)
        self.extract_embedding(dummy)

    def extract_embedding(self, aligned_112_bgr: np.ndarray) -> np.ndarray:
        """Trích xuất vector đơn vị 128 chiều (||e||_2 = 1) từ ảnh khuôn mặt đã căn chỉnh 112x112."""
        if aligned_112_bgr.shape[:2] != (112, 112):
            aligned_112_bgr = cv2.resize(
                aligned_112_bgr, (112, 112), interpolation=cv2.INTER_LINEAR
            )
        with self._infer_lock:
            feat = self._sface.feature(aligned_112_bgr)
        vec = np.asarray(feat, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return vec

    def extract_aggregated_embedding(self, aligned_faces: Sequence[np.ndarray]) -> np.ndarray:
        """
        Trích xuất và gộp trung bình chuẩn hóa trên Top-K khung hình sắc nét nhất của cùng 1 Track:
            e_bar = sum(e_k) / ||sum(e_k)||_2
        """
        if not aligned_faces:
            raise ValueError("Danh sách khuôn mặt rỗng khi trích xuất vector.")
        vecs = [self.extract_embedding(img) for img in aligned_faces]
        mean_vec = np.sum(vecs, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-6:
            mean_vec /= norm
        return mean_vec

    def rebuild_index(self, records: List[EnrolledVectorRecord]) -> None:
        """Cập nhật nóng CSDL vector và dựng cây chỉ mục FLANN KD-Tree mà không cần khởi động lại."""
        with self._index_lock:
            self._records = list(records)
            if not self._records:
                self._matrix = None
                self._flann = None
                return

            mat = np.vstack([r.embedding.astype(np.float32) for r in self._records])
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-6)
            self._matrix = (mat / norms).astype(np.float32)

            use_flann = self.matcher_type == "flann" or (
                self.matcher_type == "auto" and len(self._records) >= 200
            )
            if use_flann and len(self._records) >= 4:
                index_params: Dict[str, object] = {
                    "algorithm": FLANN_INDEX_KDTREE,
                    "trees": self.flann_trees,
                }
                self._flann = cv2.flann_Index(self._matrix, index_params)
            else:
                self._flann = None

    @property
    def enrolled_vector_count(self) -> int:
        with self._index_lock:
            return len(self._records)

    @property
    def enrolled_student_count(self) -> int:
        with self._index_lock:
            return len({r.student_id for r in self._records})

    def match(
        self,
        query_embedding: np.ndarray,
        threshold: Optional[float] = None,
        force_method: Optional[str] = None,
    ) -> MatchCandidate:
        """
        Tra cứu danh tính gần nhất bằng Brute-Force hoặc FLANN KD-Tree.
        Với vector đơn vị ||a||=||b||=1: ||a - b||_2^2 = 2 - 2*cos(a, b) => cos(a, b) = 1 - d^2 / 2.
        """
        thresh = self.cosine_threshold if threshold is None else threshold
        q = np.asarray(query_embedding, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-6:
            q = q / q_norm

        with self._index_lock:
            if self._matrix is None or len(self._records) == 0:
                return MatchCandidate(False, None, "Chua co du lieu SV", "", 0.0, "empty")

            method = (force_method or self.matcher_type).lower()
            use_flann = (method == "flann") or (
                method == "auto" and self._flann is not None and len(self._records) >= 200
            )

            if use_flann:
                if self._flann is None:
                    self._flann = cv2.flann_Index(
                        self._matrix, {"algorithm": FLANN_INDEX_KDTREE, "trees": self.flann_trees}
                    )
                k = min(5, len(self._records))
                indices, dists_sq = self._flann.knnSearch(
                    q.reshape(1, -1), k, params={"checks": self.flann_checks}
                )
                best_idx = int(indices[0, 0])
                # Tính lại tích vô hướng chính xác trên top-k ứng viên từ FLANN
                cand_indices = indices[0]
                sims = self._matrix[cand_indices] @ q
                local_best = int(np.argmax(sims))
                best_idx = int(cand_indices[local_best])
                best_sim = float(sims[local_best])
                used = "FLANN-KDTree"
            else:
                sims = self._matrix @ q
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                used = "Brute-Force"

            rec = self._records[best_idx]
            if best_sim >= thresh:
                return MatchCandidate(
                    is_matched=True,
                    student_id=rec.student_id,
                    full_name=rec.full_name,
                    class_name=rec.class_name,
                    cosine_score=best_sim,
                    matcher_used=used,
                )

            return MatchCandidate(
                is_matched=False,
                student_id=None,
                full_name="Nguoi la / Chua dang ky",
                class_name="",
                cosine_score=best_sim,
                matcher_used=used,
            )
