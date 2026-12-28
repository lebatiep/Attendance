"""
CÔNG CỤ THU THẬP DỮ LIỆU KHUÔN MẶT CẢ LỚP & ĐĂNG KÝ SINH VIÊN (ENROLLMENT TOOL)
Thiết kế tối ưu cho buổi thu thập dữ liệu thực tế trên Laptop MSI Gaming GF63:
1. Chế độ Hàng đợi Liên tục (Live Queue Mode): Giữ webcam mở liên tục, từng bạn trong lớp ngồi vào
   nhập MSSV + Họ Tên -> tự động hướng dẫn chụp 5 góc mặt chuẩn hóa trong ~5-7 giây/bạn.
2. Lưu đồng thời:
   - Vector đặc trưng 128-D (SFace) vào SQLite (data/attendance.db).
   - Ảnh đã căn chỉnh Affine 112x112 + Ảnh khung hình gốc + meta.json vào data/enrolled_faces/<MSSV>/
     để bộ công cụ benchmarks/ tự động vẽ đường cong ROC/PR và Ablation Study trên dữ liệu thật của lớp!
3. Chế độ Nhập hàng loạt từ thư mục ảnh (--import-folder) nếu các bạn gửi ảnh chân dung qua Zalo/Drive.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import queue
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.camera import ThreadedCamera
from src.config_loader import ENROLLED_DIR, load_config
from src.database import AttendanceDatabase
from src.detector import FaceDetector
from src.geometry_3d import (
    FaceDetection,
    PoseEstimate,
    align_face_5pts,
    estimate_distance_pinhole_cm,
    estimate_head_pose_5pts,
)
from src.preprocessing import IlluminationNormalizer
from src.quality import compute_sharpness_metrics
from src.recognizer import FaceRecognizerEngine
from src.roster import import_roster
from src.ui_renderer import _get_font

# 5 bước thu thập góc mặt đa chiều (Thẳng - Quay trái - Quay phải - Ngửa lên - Cúi xuống)
POSE_STEPS: List[Tuple[str, str, str]] = [
    ("frontal", "Mẫu 1/5: Nhìn THẲNG chính diện vào camera", "1. Nhìn thẳng"),
    ("left_15", "Mẫu 2/5: Quay nhẹ mặt sang TRÁI theo mũi tên (~15°)", "2. Quay trái"),
    ("right_15", "Mẫu 3/5: Quay nhẹ mặt sang PHẢI theo mũi tên (~15°)", "3. Quay phải"),
    ("pitch_up", "Mẫu 4/5: Hơi NGỬA nhẹ mặt LÊN theo mũi tên (~10-15°)", "4. Ngửa lên"),
    ("pitch_down", "Mẫu 5/5: Hơi CÚI nhẹ mặt XUỐNG theo mũi tên (~10-15°)", "5. Cúi xuống"),
]


def _evaluate_pose_step(
    step_tag: str,
    pose: PoseEstimate,
    base_yaw: float = 0.0,
    base_pitch: float = 0.495,
) -> Tuple[bool, str]:
    """Kiểm tra góc mặt hiện tại có khớp bước hướng dẫn không và trả về lời nhắc cụ thể."""
    if abs(pose.roll_deg) > 26.0:
        return False, "Đầu đang nghiêng sang vai - Hãy giữ thẳng cổ rồi xoay theo mũi tên"

    dyaw = pose.signed_yaw - base_yaw
    dpitch = pose.pitch_ratio - base_pitch

    if step_tag == "frontal":
        if pose.yaw_asymmetry > 0.18:
            side = "TRÁI" if pose.signed_yaw > 0 else "PHẢI"
            return False, f"Mặt đang hơi lệch — Hãy quay nhẹ sang {side} để nhìn chính diện"
        if pose.pitch_ratio < 0.37:
            return False, "Đang hơi ngửa mặt — Hãy hạ nhẹ cằm xuống nhìn thẳng camera"
        if pose.pitch_ratio > 0.62:
            return False, "Đang hơi cúi mặt — Hãy nâng nhẹ cằm lên nhìn thẳng camera"
        return True, "Góc chính diện ĐẠT CHUẨN! Giữ yên để chụp..."

    if step_tag == "left_15":
        if dyaw > 0.08:
            return False, "Đang quay ngược sang PHẢI — Hãy quay sang TRÁI theo mũi tên!"
        if dyaw > -0.10:
            return False, "Hãy từ từ quay mặt sang TRÁI thêm một chút theo mũi tên"
        if dyaw < -0.58:
            return False, "Quay trái hơi nhiều — Hãy trả nhẹ mặt lại một chút"
        return True, "Góc quay TRÁI đạt chuẩn! Giữ yên để chụp..."

    if step_tag == "right_15":
        if dyaw < -0.08:
            return False, "Đang quay ngược sang TRÁI — Hãy quay sang PHẢI theo mũi tên!"
        if dyaw < 0.10:
            return False, "Hãy từ từ quay mặt sang PHẢI thêm một chút theo mũi tên"
        if dyaw > 0.58:
            return False, "Quay phải hơi nhiều — Hãy trả nhẹ mặt lại một chút"
        return True, "Góc quay PHẢI đạt chuẩn! Giữ yên để chụp..."

    if step_tag == "pitch_up":
        if pose.yaw_asymmetry > 0.28:
            return False, "Hãy hướng mặt về chính diện rồi hơi NGỬA nhẹ cằm LÊN"
        if dpitch > 0.04:
            return False, "Đang hơi cúi xuống — Hãy NGỬA nhẹ mặt LÊN theo mũi tên!"
        if dpitch > -0.042:
            return False, "Hãy hơi NGỬA nhẹ cằm LÊN thêm một chút theo mũi tên"
        return True, "Góc NGỬA LÊN đạt chuẩn! Giữ yên để chụp..."

    if step_tag == "pitch_down":
        if pose.yaw_asymmetry > 0.28:
            return False, "Hãy hướng mặt về chính diện rồi hơi CÚI nhẹ đầu XUỐNG"
        if dpitch < -0.04:
            return False, "Đang hơi ngửa lên — Hãy CÚI nhẹ mặt XUỐNG theo mũi tên!"
        if dpitch < 0.042:
            return False, "Hãy hơi CÚI nhẹ mặt XUỐNG thêm một chút theo mũi tên"
        return True, "Góc CÚI XUỐNG đạt chuẩn! Giữ yên để chụp..."

    return True, "Góc mặt ĐẠT CHUẨN!"


def _draw_minimal_face_box(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
) -> None:
    """Chỉ vẽ 4 góc mảnh tối giản quanh khuôn mặt (không vẽ khung kín hay chấm landmark)."""
    x1, y1, x2, y2 = rect
    arm = max(14, min(26, int(0.16 * min(x2 - x1, y2 - y1))))
    for px, py, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(canvas, (px, py), (px + sx * arm, py), color, 2, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (px, py + sy * arm), color, 2, cv2.LINE_AA)


def _draw_pose_guide_overlay(
    canvas: np.ndarray,
    step_tag: str,
    face_rect: Optional[Tuple[int, int, int, int]],
    hint_ok: bool,
) -> None:
    """Vẽ 1 mũi tên nét mảnh đơn giản chỉ hướng ngay cạnh khung mặt."""
    if step_tag == "frontal":
        return

    col = (90, 230, 115) if hint_ok else (235, 235, 235)
    if face_rect is not None:
        x1, y1, x2, y2 = face_rect
    else:
        x1, y1, x2, y2 = 540, 220, 740, 450

    fcx = (x1 + x2) // 2
    fcy = (y1 + y2) // 2
    gap = 22
    length = 56

    if step_tag == "left_15":
        sx = max(90, x1 - gap)
        cv2.arrowedLine(canvas, (sx, fcy), (sx - length, fcy), col, 3, cv2.LINE_AA, tipLength=0.28)
    elif step_tag == "right_15":
        sx = min(1190, x2 + gap)
        cv2.arrowedLine(canvas, (sx, fcy), (sx + length, fcy), col, 3, cv2.LINE_AA, tipLength=0.28)
    elif step_tag == "pitch_up":
        sy = max(160, y1 - gap)
        cv2.arrowedLine(canvas, (fcx, sy), (fcx, sy - length), col, 3, cv2.LINE_AA, tipLength=0.28)
    elif step_tag == "pitch_down":
        sy = min(510, y2 + gap)
        cv2.arrowedLine(canvas, (fcx, sy), (fcx, sy + length), col, 3, cv2.LINE_AA, tipLength=0.28)


def _render_enroll_hud(
    frame_bgr: np.ndarray,
    student_id: str,
    full_name: str,
    class_name: str,
    step_idx: int,
    total_steps: int,
    step_tag: str,
    instruction: str,
    status_hint: str,
    hint_ok: bool,
    det: Optional[FaceDetection],
    dist_cm: float,
    captured_thumbs: List[np.ndarray],
) -> np.ndarray:
    canvas = cv2.resize(frame_bgr, (1280, 720), interpolation=cv2.INTER_LINEAR)
    sh, sw = frame_bgr.shape[:2]
    sx, sy = 1280.0 / sw, 720.0 / sh

    ov = canvas.copy()
    cv2.rectangle(ov, (0, 0), (1280, 88), (20, 22, 26), -1)
    cv2.rectangle(ov, (0, 580), (1280, 720), (20, 22, 26), -1)
    cv2.addWeighted(ov, 0.78, canvas, 0.22, 0, canvas)

    face_rect: Optional[Tuple[int, int, int, int]] = None
    if det is not None:
        x1, y1, x2, y2 = [int(v * s) for v, s in zip(det.bbox, (sx, sy, sx, sy))]
        face_rect = (x1, y1, x2, y2)
        col = (90, 230, 115) if hint_ok else (225, 225, 225)
        _draw_minimal_face_box(canvas, face_rect, col)

    if step_idx < total_steps:
        _draw_pose_guide_overlay(canvas, step_tag, face_rect, hint_ok)

    # 5 ô ảnh mẫu nhỏ gọn ở góc dưới bên trái
    for i in range(total_steps):
        tx = 28 + i * 112
        ty = 590
        if i < len(captured_thumbs):
            th = cv2.resize(captured_thumbs[i], (84, 84))
            canvas[ty : ty + 84, tx : tx + 84] = th
            cv2.rectangle(canvas, (tx, ty), (tx + 84, ty + 84), (90, 230, 115), 2)
        elif i == step_idx:
            cv2.rectangle(canvas, (tx, ty), (tx + 84, ty + 84), (225, 225, 225), 2)
        else:
            cv2.rectangle(canvas, (tx, ty), (tx + 84, ty + 84), (85, 90, 98), 1)

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    draw.text(
        (28, 12),
        f"THU THẬP KHUÔN MẶT  |  {full_name}  (MSV: {student_id})",
        font=_get_font(19, True),
        fill=(140, 220, 255),
    )
    draw.text(
        (28, 46),
        f"{instruction}   [{step_idx}/{total_steps}]",
        font=_get_font(18, True),
        fill=(110, 245, 135) if step_idx >= total_steps else (245, 245, 245),
    )

    for i, (_, _, short_lbl) in enumerate(POSE_STEPS[:total_steps]):
        tx = 28 + i * 112
        done_i = i < len(captured_thumbs)
        active_i = i == step_idx
        lbl_col = (110, 240, 130) if done_i else ((240, 240, 240) if active_i else (140, 145, 155))
        draw.text((tx, 680), short_lbl, font=_get_font(13, active_i), fill=lbl_col)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def save_enrolled_samples_to_disk_and_db(
    student_id: str,
    full_name: str,
    class_name: str,
    samples: List[Tuple[str, np.ndarray, np.ndarray, List[float]]],
    recognizer: FaceRecognizerEngine,
    db: AttendanceDatabase,
) -> int:
    """
    samples: danh sách (pose_tag, aligned_112_bgr, raw_frame_bgr, bbox_xyxy).
    Lưu cả file ảnh + meta.json lên đĩa và cập nhật vector 128-D vào SQLite.
    """
    sid = student_id.strip().upper()
    stu_dir = ENROLLED_DIR / sid
    stu_dir.mkdir(parents=True, exist_ok=True)
    for old_f in stu_dir.glob("*.jpg"):
        old_f.unlink(missing_ok=True)

    embeddings_to_save: List[Tuple[str, np.ndarray]] = []
    meta_items = []
    avatar_path = ""

    for idx, (tag, aligned_112, raw_bgr, bbox_list) in enumerate(samples, start=1):
        al_file = stu_dir / f"aligned_{idx:02d}_{tag}.jpg"
        raw_file = stu_dir / f"raw_{idx:02d}_{tag}.jpg"
        ok_a, buf_a = cv2.imencode(".jpg", aligned_112, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok_a:
            buf_a.tofile(str(al_file))
        ok_r, buf_r = cv2.imencode(".jpg", raw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok_r:
            buf_r.tofile(str(raw_file))
        if idx == 1:
            avatar_path = str(al_file)

        vec = recognizer.extract_embedding(aligned_112)
        embeddings_to_save.append((tag, vec))
        meta_items.append(
            {
                "index": idx,
                "pose_tag": tag,
                "aligned_file": al_file.name,
                "raw_file": raw_file.name,
                "gt_bbox": [round(float(x), 2) for x in bbox_list],
            }
        )

    meta_payload = {
        "student_id": sid,
        "full_name": full_name.strip(),
        "class_name": class_name.strip(),
        "num_samples": len(samples),
        "video_clip": "clip_5s.mp4" if (stu_dir / "clip_5s.mp4").exists() else "",
        "samples": meta_items,
    }
    with open(stu_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, ensure_ascii=False, indent=2)

    db.upsert_student(sid, full_name.strip(), class_name.strip(), avatar_path=avatar_path)
    saved_cnt = db.save_student_embeddings(sid, embeddings_to_save, replace_existing=True)
    return saved_cnt


# ------------------------------------------------------------------------------
# THU THẬP VIDEO NGẮN 5 GIÂY & TỰ ĐỘNG TRÍCH XUẤT KEYFRAME PHÍA SAU (BACKGROUND)
# ------------------------------------------------------------------------------
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}


@dataclass
class KeyframeCandidate:
    frame_idx: int
    norm_time: float
    aligned_112: np.ndarray
    raw_bgr: np.ndarray
    bbox: List[float]
    signed_yaw: float
    pitch_ratio: float
    roll_deg: float
    sharpness: float
    det_score: float
    quality: float


def _encode_preview_b64(bgr_112: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_112, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def save_video_clip_mp4(frames: List[np.ndarray], dst_path: Path, fps: float = 15.0) -> bool:
    """Lưu đoạn video 5 giây ra đĩa an toàn với đường dẫn Unicode trên Windows."""
    if not frames:
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    eff_fps = float(np.clip(fps, 8.0, 30.0))
    h0, w0 = frames[0].shape[:2]
    if w0 > 960:
        scale = 960.0 / w0
        out_w, out_h = 960, int(round(h0 * scale))
    else:
        out_w, out_h = w0, h0
    # Đảm bảo kích thước chẵn cho codec mp4v
    out_w -= out_w % 2
    out_h -= out_h % 2

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".mp4")
    try:
        import os

        os.close(tmp_fd)
    except Exception:
        pass

    tmp_path = Path(tmp_name)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_path), fourcc, eff_fps, (out_w, out_h))
        if not writer.isOpened():
            return False
        for frm in frames:
            if frm.shape[1] != out_w or frm.shape[0] != out_h:
                frm_out = cv2.resize(frm, (out_w, out_h), interpolation=cv2.INTER_AREA)
            else:
                frm_out = frm
            writer.write(frm_out)
        writer.release()
        if tmp_path.exists() and tmp_path.stat().st_size > 256:
            shutil.move(str(tmp_path), str(dst_path))
            return True
        return False
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _classify_keyframe_pose_tag(yaw: float, pitch: float, rank_idx: int) -> str:
    if rank_idx == 0:
        return "kf01_frontal"
    if yaw <= -0.075:
        return f"kf{rank_idx + 1:02d}_left"
    if yaw >= 0.075:
        return f"kf{rank_idx + 1:02d}_right"
    if pitch <= 0.445:
        return f"kf{rank_idx + 1:02d}_up"
    if pitch >= 0.545:
        return f"kf{rank_idx + 1:02d}_down"
    return f"kf{rank_idx + 1:02d}_sharp"


def extract_best_keyframes_from_frames(
    frames: List[np.ndarray],
    normalizer: IlluminationNormalizer,
    detector: FaceDetector,
    cfg: Dict[str, Any],
    num_keyframes: int = 5,
) -> List[Tuple[str, np.ndarray, np.ndarray, List[float]]]:
    """
    Tự động phân tích đoạn video ~5 giây và chọn ra N Keyframes chuẩn & sắc nét nhất:
    1. Quét các khung hình trong video, khử ngược sáng YCbCr-CLAHE & phát hiện 5 điểm mốc YuNet.
    2. Chấm điểm chất lượng tổng hợp (Phương sai độ nét Laplacian + Độ tin cậy mặt + Độ cân bằng Roll)
       để loại bỏ các frame bị nhòe chuyển động (Motion Blur) hoặc chớp mắt/che mặt.
    3. Chọn Keyframe bằng thuật toán Farthest-Point Sampling trên không gian (Yaw, Pitch, Time):
       - Keyframe 1: Khung hình chính diện sắc nét nhất làm ảnh gốc chuẩn.
       - Keyframe 2..5: Các khung hình sắc nét có góc xoay đầu đa dạng nhất và trải đều theo thời gian.
    """
    if not frames:
        return []

    total = len(frames)
    # Lấy mẫu tối đa ~65 frame trải đều đoạn 5s để xử lý ngầm cực nhanh (~0.3s trên CPU)
    step = max(1, total // 65)
    sampled_indices = list(range(0, total, step))

    min_lap = float(cfg["quality"].get("min_laplacian_var", 28.0))
    focal_px = float(cfg["geometry_pinhole"].get("focal_length_px", 640.0))
    face_w_cm = float(cfg["geometry_pinhole"].get("avg_face_width_cm", 15.0))

    all_detected: List[KeyframeCandidate] = []
    for f_idx in sampled_indices:
        raw_bgr = frames[f_idx]
        if raw_bgr is None or raw_bgr.size == 0:
            continue
        proc = normalizer.apply(raw_bgr)
        dets = detector.detect(proc)
        if not dets:
            continue
        primary = dets[0]
        dist_cm = estimate_distance_pinhole_cm(primary.width, proc.shape[1], focal_px, face_w_cm)
        if dist_cm < 25.0 or dist_cm > 195.0:
            continue

        pose = estimate_head_pose_5pts(primary.landmarks, max_yaw_asymmetry=0.58)
        if abs(pose.roll_deg) > 32.0:
            continue

        aligned = align_face_5pts(proc, primary.landmarks)
        lap_var, _ = compute_sharpness_metrics(aligned)

        rh, rw = raw_bgr.shape[:2]
        if rw > 640:
            sc = 640.0 / rw
            raw_compact = cv2.resize(raw_bgr, (640, int(rh * sc)), interpolation=cv2.INTER_AREA)
            bbox_scaled = [float(v * sc) for v in primary.bbox.tolist()]
        else:
            raw_compact = raw_bgr.copy()
            bbox_scaled = [float(v) for v in primary.bbox.tolist()]

        sharp_norm = min(1.0, float(lap_var) / 130.0)
        roll_score = max(0.0, 1.0 - abs(float(pose.roll_deg)) / 32.0)
        det_conf = min(1.0, max(0.0, float(primary.score)))
        quality = 0.65 * sharp_norm + 0.20 * det_conf + 0.15 * roll_score

        all_detected.append(
            KeyframeCandidate(
                frame_idx=f_idx,
                norm_time=float(f_idx) / max(1.0, float(total - 1)),
                aligned_112=aligned,
                raw_bgr=raw_compact,
                bbox=bbox_scaled,
                signed_yaw=float(pose.signed_yaw),
                pitch_ratio=float(pose.pitch_ratio),
                roll_deg=float(pose.roll_deg),
                sharpness=float(lap_var),
                det_score=det_conf,
                quality=quality,
            )
        )

    if not all_detected:
        return []

    # Ưu tiên các khung hình vượt ngưỡng độ nét; nếu webcam phòng tối làm toàn bộ hơi mềm thì giữ Top 60% nét nhất
    sharp_pool = [c for c in all_detected if c.sharpness >= max(16.0, min_lap * 0.75)]
    if len(sharp_pool) < min(num_keyframes, len(all_detected)):
        by_sharp = sorted(all_detected, key=lambda c: c.sharpness, reverse=True)
        keep_n = max(min(num_keyframes * 2, len(by_sharp)), int(len(by_sharp) * 0.6))
        sharp_pool = by_sharp[:keep_n]

    # Keyframe 1: Khung hình chính diện & sắc nét nhất
    best_frontal = max(
        sharp_pool,
        key=lambda c: c.quality - 1.35 * abs(c.signed_yaw) - 1.35 * abs(c.pitch_ratio - 0.495),
    )
    selected: List[KeyframeCandidate] = [best_frontal]

    # Keyframe 2..N: Farthest-Point Sampling kết hợp Đa dạng góc đầu (Yaw/Pitch) + Độ nét + Khoảng cách thời gian
    while len(selected) < min(num_keyframes, len(sharp_pool)):
        best_cand: Optional[KeyframeCandidate] = None
        best_score = -1e9
        for c in sharp_pool:
            if any(c is s for s in selected):
                continue
            min_pose_dist = min(
                math.hypot((c.signed_yaw - s.signed_yaw) / 0.15, (c.pitch_ratio - s.pitch_ratio) / 0.07)
                for s in selected
            )
            min_time_dist = min(abs(c.norm_time - s.norm_time) for s in selected)
            score = min_pose_dist + 0.34 * c.quality + 0.24 * min_time_dist
            if score > best_score:
                best_score = score
                best_cand = c
        if best_cand is None:
            break
        selected.append(best_cand)

    results: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = []
    for rank_i, kf in enumerate(selected):
        tag = _classify_keyframe_pose_tag(kf.signed_yaw, kf.pitch_ratio, rank_i)
        results.append((tag, kf.aligned_112.copy(), kf.raw_bgr.copy(), list(kf.bbox)))

    # Phòng trường hợp video quá ngắn chỉ bắt được 1-4 frame có mặt: bổ sung đối xứng gương để đủ 5 vector
    if 0 < len(results) < num_keyframes:
        base_tag, base_al, base_raw, base_box = results[0]
        flipped = cv2.flip(base_al, 1)
        results.append(("kf_mirror", flipped, base_raw.copy(), list(base_box)))
        idx_extra = 1
        while len(results) < num_keyframes:
            src_al = results[idx_extra % len(results)][1]
            lut = np.array(
                [min(255, int(((i / 255.0) ** (0.86 if idx_extra % 2 else 1.15)) * 255.0 + 0.5)) for i in range(256)],
                dtype=np.uint8,
            )
            results.append((f"kf_aug_{idx_extra:02d}", cv2.LUT(src_al, lut), base_raw.copy(), list(base_box)))
            idx_extra += 1

    return results[:num_keyframes]


def extract_best_keyframes_from_video_file(
    video_path: Path,
    normalizer: IlluminationNormalizer,
    detector: FaceDetector,
    cfg: Dict[str, Any],
    num_keyframes: int = 5,
) -> List[Tuple[str, np.ndarray, np.ndarray, List[float]]]:
    """Đọc tệp video (.mp4/.mov/.avi/.webm) và tự động rút trích bộ Keyframes chuẩn nhất."""
    tmp_copy: Optional[Path] = None
    open_path = video_path
    try:
        # Sao chép ra temp ASCII nếu đường dẫn chứa ký tự Unicode đặc biệt trên Windows
        try:
            str(video_path).encode("ascii")
        except UnicodeEncodeError:
            fd, tname = tempfile.mkstemp(suffix=video_path.suffix or ".mp4")
            import os

            os.close(fd)
            tmp_copy = Path(tname)
            shutil.copy2(str(video_path), str(tmp_copy))
            open_path = tmp_copy

        cap = cv2.VideoCapture(str(open_path))
        if not cap.isOpened():
            return []
        frames: List[np.ndarray] = []
        max_read_frames = 300  # Tối đa ~10 giây @ 30fps
        while len(frames) < max_read_frames:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            frames.append(frm)
        cap.release()
        return extract_best_keyframes_from_frames(frames, normalizer, detector, cfg, num_keyframes=num_keyframes)
    finally:
        if tmp_copy is not None and tmp_copy.exists():
            tmp_copy.unlink(missing_ok=True)


@dataclass
class VideoKeyframeJob:
    job_id: str
    student_id: str
    full_name: str
    class_name: str
    frames: List[np.ndarray] = field(repr=False)
    fps: float = 15.0


class AsyncVideoKeyframeQueue:
    """
    Hàng đợi xử lý Keyframe chạy ngầm (Background Worker Thread):
    Ngay khi sinh viên quay xong đoạn video 5 giây, video được đẩy vào hàng đợi này để tự động
    lưu clip_5s.mp4 + chọn 5 Keyframes sắc nét nhất + trích xuất vector SFace 128-D ở phía sau,
    giúp màn hình thu thập giải phóng ngay lập tức cho sinh viên tiếp theo nhập MSV!
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        detector: FaceDetector,
        recognizer: FaceRecognizerEngine,
        db: AttendanceDatabase,
        on_student_ready: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.recognizer = recognizer
        self.db = db
        self.on_student_ready = on_student_ready
        # Tạo bộ chuẩn hóa CLAHE riêng cho luồng worker để an toàn đa luồng C++ 100%
        self._worker_normalizer = IlluminationNormalizer(
            clip_limit=float(cfg["preprocessing"]["clahe_clip_limit"]),
            grid_size=int(cfg["preprocessing"]["clahe_grid_size"]),
        )
        self._q: "queue.Queue[Optional[VideoKeyframeJob]]" = queue.Queue()
        self._lock = threading.Lock()
        self._jobs_meta: List[Dict[str, Any]] = []
        self._pending_count: int = 0
        self._stopped = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="KeyframeWorker")
        self._worker.start()

    def enqueue(
        self,
        student_id: str,
        full_name: str,
        class_name: str,
        frames: List[np.ndarray],
        fps: float = 15.0,
    ) -> Dict[str, Any]:
        sid = student_id.strip().upper()
        job_id = f"{sid}_{int(time.time() * 1000)}"
        meta = {
            "job_id": job_id,
            "student_id": sid,
            "full_name": full_name.strip(),
            "status": "queued",
            "recorded_frames": len(frames),
            "saved_samples": 0,
            "thumbs": [],
            "message": f"Đã thu video 5s ({len(frames)} frames) — Đang chờ tách Keyframe ngầm...",
            "timestamp": time.strftime("%H:%M:%S"),
        }
        with self._lock:
            self._pending_count += 1
            self._jobs_meta.insert(0, meta)
            if len(self._jobs_meta) > 25:
                self._jobs_meta = self._jobs_meta[:25]

        self._q.put(
            VideoKeyframeJob(
                job_id=job_id,
                student_id=sid,
                full_name=full_name.strip(),
                class_name=class_name.strip(),
                frames=frames,
                fps=fps,
            )
        )
        return dict(meta)

    def _update_meta(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            for item in self._jobs_meta:
                if item["job_id"] == job_id:
                    item.update(updates)
                    break

    def _worker_loop(self) -> None:
        num_kf = int(self.cfg.get("enrollment", {}).get("samples_per_student", 5))
        while not self._stopped:
            job = self._q.get()
            if job is None:
                self._q.task_done()
                break

            self._update_meta(
                job.job_id,
                status="processing",
                message=f"Đang chấm điểm độ nét & chọn {num_kf} Keyframes chuẩn nhất cho {job.full_name}...",
            )
            try:
                stu_dir = ENROLLED_DIR / job.student_id
                stu_dir.mkdir(parents=True, exist_ok=True)
                clip_path = stu_dir / "clip_5s.mp4"
                save_video_clip_mp4(job.frames, clip_path, fps=job.fps)

                keyframes = extract_best_keyframes_from_frames(
                    job.frames,
                    self._worker_normalizer,
                    self.detector,
                    self.cfg,
                    num_keyframes=num_kf,
                )
                if not keyframes:
                    self._update_meta(
                        job.job_id,
                        status="failed",
                        message=f"Không tìm thấy khuôn mặt rõ trong video 5s của {job.full_name} ({job.student_id})!",
                    )
                else:
                    cnt = save_enrolled_samples_to_disk_and_db(
                        job.student_id,
                        job.full_name,
                        job.class_name,
                        keyframes,
                        self.recognizer,
                        self.db,
                    )
                    if self.on_student_ready is not None:
                        try:
                            self.on_student_ready(job.student_id)
                        except Exception:
                            pass
                    thumbs = [_encode_preview_b64(kf[1]) for kf in keyframes]
                    self._update_meta(
                        job.job_id,
                        status="completed",
                        saved_samples=cnt,
                        thumbs=thumbs,
                        message=f"Đã tự động chọn & lưu {cnt} Keyframes chuẩn nhất cho {job.full_name} ({job.student_id})!",
                    )
            except Exception as exc:
                self._update_meta(
                    job.job_id,
                    status="failed",
                    message=f"Lỗi xử lý video {job.student_id}: {exc}",
                )
            finally:
                with self._lock:
                    self._pending_count = max(0, self._pending_count - 1)
                # Giải phóng bộ nhớ RAM của danh sách frame thô ngay sau khi xử lý xong
                job.frames.clear()
                self._q.task_done()

    def wait_all(self, timeout: Optional[float] = None) -> None:
        t0 = time.perf_counter()
        while True:
            with self._lock:
                if self._pending_count == 0:
                    return
            if timeout is not None and (time.perf_counter() - t0) >= timeout:
                return
            time.sleep(0.05)

    def status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "pending_count": self._pending_count,
                "jobs": [dict(j) for j in self._jobs_meta[:8]],
            }


def capture_5s_video_clip_interactive(
    cam: ThreadedCamera,
    detector: FaceDetector,
    student_id: str,
    full_name: str,
    duration_sec: float = 5.0,
) -> Tuple[List[np.ndarray], float]:
    """Quay nhanh đoạn video 5 giây trên cửa sổ Desktop với thanh đếm ngược tối giản."""
    win_name = "Quay Video 5 Giay Thu Thap Dataset - CV Attendance"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)

    frames: List[np.ndarray] = []
    t_start = time.perf_counter()
    last_det: Optional[FaceDetection] = None
    frame_counter = 0

    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= duration_sec:
            break

        ok, raw_frame, _, _ = cam.read()
        if not ok or raw_frame is None:
            time.sleep(0.01)
            continue

        frames.append(raw_frame.copy())
        frame_counter += 1
        if frame_counter % 3 == 1:
            dets = detector.detect(raw_frame)
            last_det = dets[0] if dets else None

        vis = cv2.resize(raw_frame, (960, 540), interpolation=cv2.INTER_AREA)
        sh, sw = raw_frame.shape[:2]
        if last_det is not None:
            sx, sy = 960.0 / sw, 540.0 / sh
            rect = tuple(int(v * s) for v, s in zip(last_det.bbox, (sx, sy, sx, sy)))
            _draw_minimal_face_box(vis, rect, (90, 230, 115))  # type: ignore[arg-type]

        remain = max(0.0, duration_sec - elapsed)
        prog = min(1.0, elapsed / duration_sec)

        ov = vis.copy()
        cv2.rectangle(ov, (0, 0), (960, 56), (20, 24, 32), -1)
        cv2.addWeighted(ov, 0.75, vis, 0.25, 0, vis)
        cv2.circle(vis, (28, 28), 7, (60, 60, 245), -1, cv2.LINE_AA)

        pil_img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        draw.text(
            (46, 15),
            f"REC {remain:0.1f}s  |  {full_name} ({student_id})  —  Nhìn camera & xoay nhẹ mặt tự nhiên",
            font=_get_font(17, True),
            fill=(245, 247, 250),
        )
        vis = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

        # Thanh tiến trình mỏng 6px ở cạnh dưới
        cv2.rectangle(vis, (0, 534), (960, 540), (45, 50, 60), -1)
        cv2.rectangle(vis, (0, 534), (int(960 * prog), 540), (90, 230, 115), -1)

        cv2.imshow(win_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC hủy
            frames.clear()
            break

    cv2.destroyWindow(win_name)
    actual_dur = max(0.2, time.perf_counter() - t_start)
    eff_fps = len(frames) / actual_dur if frames else 15.0
    return frames, eff_fps


def capture_one_student_interactive(
    cam: ThreadedCamera,
    normalizer: IlluminationNormalizer,
    detector: FaceDetector,
    recognizer: FaceRecognizerEngine,
    db: AttendanceDatabase,
    cfg: Dict,
    student_id: str,
    full_name: str,
    class_name: str,
) -> bool:
    win_name = "Thu Thap Du Lieu Khuon Mat - CV Attendance (1280x720)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)

    min_lap = float(cfg["quality"].get("min_laplacian_var", 32.0))
    interval_sec = float(cfg["enrollment"].get("auto_capture_interval_sec", 0.65))
    focal_px = float(cfg["geometry_pinhole"].get("focal_length_px", 640.0))
    face_w_cm = float(cfg["geometry_pinhole"].get("avg_face_width_cm", 15.0))

    collected: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = []
    thumbs: List[np.ndarray] = []
    last_snap_ts = time.perf_counter()
    hold_ready_sec = 0.0
    hold_target_sec = 0.25
    base_yaw = 0.0
    base_pitch = 0.495

    while len(collected) < len(POSE_STEPS):
        ok, raw_frame, dt, _ = cam.read()
        if not ok or raw_frame is None:
            continue

        proc = normalizer.apply(raw_frame)
        dets = detector.detect(proc)
        primary = dets[0] if dets else None

        step_idx = len(collected)
        step_tag, step_instruction, _ = POSE_STEPS[step_idx]

        hint_ok = False
        hint_msg = "Chưa thấy khuôn mặt - Hãy ngồi vào khung oval giữa màn hình"
        dist_cm = 0.0
        aligned_curr: Optional[np.ndarray] = None
        curr_pose: Optional[PoseEstimate] = None

        if primary is not None:
            fw = primary.width
            dist_cm = estimate_distance_pinhole_cm(fw, proc.shape[1], focal_px, face_w_cm)
            curr_pose = estimate_head_pose_5pts(primary.landmarks, max_yaw_asymmetry=0.50)
            aligned_curr = align_face_5pts(proc, primary.landmarks)
            lap_var, _ = compute_sharpness_metrics(aligned_curr)

            if dist_cm > 160.0:
                hint_msg = "Ngồi hơi xa - Hãy tiến lại gần màn hình (~65-95 cm)"
                hold_ready_sec = 0.0
            elif dist_cm < 35.0:
                hint_msg = "Ngồi quá sát - Hãy lùi nhẹ ra chút"
                hold_ready_sec = 0.0
            elif lap_var < min_lap:
                hint_msg = f"Ảnh đang hơi rung/nhòe (Độ nét={lap_var:.0f}) - Giữ yên đầu 0.3s..."
                hold_ready_sec = 0.0
            else:
                pose_matched, pose_feedback = _evaluate_pose_step(
                    step_tag, curr_pose, base_yaw=base_yaw, base_pitch=base_pitch
                )
                if not pose_matched:
                    hint_msg = pose_feedback
                    hold_ready_sec = 0.0
                else:
                    hint_ok = True
                    hold_ready_sec += dt
                    hint_msg = pose_feedback

        now = time.perf_counter()
        hud = _render_enroll_hud(
            proc,
            student_id,
            full_name,
            class_name,
            len(collected),
            len(POSE_STEPS),
            step_tag,
            step_instruction,
            hint_msg,
            hint_ok,
            primary,
            dist_cm,
            thumbs,
        )
        cv2.imshow(win_name, hud)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            print(f"[Enroll] Đã hủy thu thập cho {student_id}.")
            return False
        if key in (ord("r"), ord("R")):
            collected.clear()
            thumbs.clear()
            hold_ready_sec = 0.0
            base_yaw = 0.0
            base_pitch = 0.495
            print("[Enroll] Đã xóa mẫu tạm, bắt đầu chụp lại từ Mẫu 1/5.")
            continue

        manual_snap = (key == 32) and (primary is not None) and (aligned_curr is not None)
        auto_snap = (
            hint_ok
            and (hold_ready_sec >= hold_target_sec)
            and ((now - last_snap_ts) >= interval_sec)
            and (primary is not None)
            and (aligned_curr is not None)
        )

        if manual_snap or auto_snap:
            assert primary is not None and aligned_curr is not None
            if step_tag == "frontal" and curr_pose is not None:
                # Lấy mốc trung tính của chính sinh viên này ở Mẫu 1/5 để căn chuẩn các bước Trái/Phải/Ngửa/Cúi
                base_yaw = float(np.clip(curr_pose.signed_yaw, -0.09, 0.09))
                base_pitch = float(np.clip(curr_pose.pitch_ratio, 0.41, 0.58))
            collected.append((step_tag, aligned_curr.copy(), raw_frame.copy(), primary.bbox.tolist()))
            thumbs.append(aligned_curr.copy())
            last_snap_ts = now
            hold_ready_sec = 0.0
            print(f"  ✔ Đã chụp {step_tag} ({len(collected)}/{len(POSE_STEPS)}) cho {full_name}")

    cnt = save_enrolled_samples_to_disk_and_db(
        student_id, full_name, class_name, collected, recognizer, db
    )
    # Hiển thị màn hình hoàn tất 0.9 giây trước khi chuyển sang bạn tiếp theo
    done_hud = _render_enroll_hud(
        proc,
        student_id,
        full_name,
        class_name,
        len(POSE_STEPS),
        len(POSE_STEPS),
        "done",
        "HOÀN TẤT THU THẬP 5/5 GÓC MẶT!",
        f"Đã lưu {cnt} vector 128-D vào CSDL thành công!",
        True,
        None,
        0.0,
        thumbs,
    )
    cv2.imshow(win_name, done_hud)
    cv2.waitKey(850)
    return True


def import_students_from_folder(
    folder_path: Path,
    class_name_default: str,
    cfg: Dict,
    db: AttendanceDatabase,
    normalizer: IlluminationNormalizer,
    detector: FaceDetector,
    recognizer: FaceRecognizerEngine,
) -> int:
    """
    Nhập dữ liệu hàng loạt từ thư mục ảnh (phục vụ trường hợp các bạn trong lớp gửi ảnh qua Zalo/Drive).
    Hỗ trợ 2 cấu trúc:
    1. Thư mục con: <folder>/<MSSV>_<Ho Va Ten>/*.jpg
    2. File ảnh lẻ: <folder>/<MSSV>_<Ho Va Ten>.jpg
    """
    if not folder_path.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {folder_path}")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_exts = img_exts | VIDEO_EXTS
    grouped: Dict[Tuple[str, str], List[Path]] = {}

    for item in sorted(folder_path.iterdir()):
        if item.is_dir():
            parts = item.name.split("_", 1)
            sid = parts[0].strip().upper()
            name = parts[1].replace("_", " ").strip() if len(parts) > 1 else sid
            media = [p for p in sorted(item.iterdir()) if p.suffix.lower() in all_exts]
            if media:
                grouped[(sid, name)] = media
        elif item.is_file() and item.suffix.lower() in all_exts:
            parts = item.stem.split("_", 1)
            sid = parts[0].strip().upper()
            name = parts[1].replace("_", " ").strip() if len(parts) > 1 else sid
            grouped.setdefault((sid, name), []).append(item)

    enrolled_students = 0
    for (sid, name), media_paths in grouped.items():
        student = db.get_student(sid)
        if student:
            name = student["full_name"]
        class_name = (student or {}).get("class_name") or class_name_default
        samples: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = []

        # Nếu có video ngắn (.mp4/.mov/...), tự động chạy bộ lọc chọn 5 Keyframes chuẩn nhất
        videos = [p for p in media_paths if p.suffix.lower() in VIDEO_EXTS]
        images = [p for p in media_paths if p.suffix.lower() in img_exts]

        for vp in videos[:2]:
            kfs = extract_best_keyframes_from_video_file(vp, normalizer, detector, cfg, num_keyframes=5)
            samples.extend(kfs)
            if len(samples) >= 5:
                break

        if len(samples) < 5:
            for idx, p in enumerate(images[:8], start=1):
                raw_bytes = np.fromfile(str(p), dtype=np.uint8)
                bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                proc = normalizer.apply(bgr)
                dets = detector.detect(proc)
                if not dets:
                    print(f"  [Bỏ qua] Không tìm thấy khuôn mặt rõ trong ảnh {p.name}")
                    continue
                best_det = dets[0]
                aligned = align_face_5pts(proc, best_det.landmarks)
                samples.append((f"import_{idx:02d}", aligned, bgr, best_det.bbox.tolist()))

        if samples:
            cnt = save_enrolled_samples_to_disk_and_db(
                sid, name, class_name, samples, recognizer, db
            )
            enrolled_students += 1
            print(f"[Import] ✔ {sid} - {name}: Đã trích xuất & lưu {cnt} mẫu khuôn mặt.")
        else:
            print(f"[Import] ✘ {sid} - {name}: Không có ảnh khuôn mặt hợp lệ nào.")

    return enrolled_students


def rebuild_db_from_enrolled_dir(
    db: AttendanceDatabase,
    recognizer: FaceRecognizerEngine,
) -> int:
    """Dựng lại toàn bộ vector đặc trưng trong SQLite từ thư mục data/enrolled_faces/."""
    if not ENROLLED_DIR.exists():
        return 0
    rebuilt = 0
    for stu_dir in sorted(ENROLLED_DIR.iterdir()):
        meta_file = stu_dir / "meta.json"
        if not stu_dir.is_dir() or not meta_file.exists():
            continue
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        sid = meta["student_id"]
        name = meta["full_name"]
        cname = meta.get("class_name", "")

        embs: List[Tuple[str, np.ndarray]] = []
        avatar = ""
        for item in meta.get("samples", []):
            al_path = stu_dir / item["aligned_file"]
            if not al_path.exists():
                continue
            raw_bytes = np.fromfile(str(al_path), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if not avatar:
                avatar = str(al_path)
            vec = recognizer.extract_embedding(img)
            embs.append((item.get("pose_tag", "frontal"), vec))

        if embs:
            db.upsert_student(sid, name, cname, avatar_path=avatar)
            db.save_student_embeddings(sid, embs, replace_existing=True)
            rebuilt += 1
            print(f"[Rebuild] ✔ {sid} - {name} ({len(embs)} vectors)")
    return rebuilt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Công cụ Thu thập Dữ liệu Khuôn mặt Cả Lớp & Đăng ký Sinh viên"
    )
    parser.add_argument("--source", default=None, help="Nguồn camera (0, đường dẫn video, hoặc synthetic)")
    parser.add_argument("--id", default=None, help="MSSV (nếu muốn đăng ký nhanh 1 người từ CLI)")
    parser.add_argument("--name", default=None, help="Họ và Tên sinh viên")
    parser.add_argument("--class-name", default="", help="Tên lớp (VD: CNTT-K68)")
    parser.add_argument("--roster", default=None, help="File Excel (.xlsx) danh sách lớp: MSV, Họ tên, Lớp")
    parser.add_argument(
        "--import-folder",
        default=None,
        help="Đường dẫn thư mục ảnh chân dung để nhập hàng loạt vào CSDL",
    )
    parser.add_argument(
        "--rebuild-db",
        action="store_true",
        help="Trích xuất lại toàn bộ vector từ data/enrolled_faces/ vào SQLite",
    )
    parser.add_argument(
        "--guided",
        action="store_true",
        help="Bắt buộc mở cửa sổ hướng dẫn quay từng góc 5 mũi tên thay vì bắt tự động trong lúc gõ MSV",
    )
    args = parser.parse_args()

    cfg = load_config()
    db = AttendanceDatabase()
    if args.roster:
        n = import_roster(db, args.roster, args.class_name)
        print(f"[Danh sách lớp] ✔ Đã nạp {n} sinh viên từ {args.roster}")
    normalizer = IlluminationNormalizer(
        clip_limit=float(cfg["preprocessing"]["clahe_clip_limit"]),
        grid_size=int(cfg["preprocessing"]["clahe_grid_size"]),
    )
    detector = FaceDetector(
        detector_type="yunet",
        score_threshold=float(cfg["detection"]["score_threshold"]),
        nms_threshold=float(cfg["detection"]["nms_threshold"]),
        backend_pref=str(cfg["detection"]["backend"]),
    )
    recognizer = FaceRecognizerEngine(
        cosine_threshold=float(cfg["recognition"]["cosine_threshold"]),
        backend_pref=str(cfg["detection"]["backend"]),
    )

    if args.rebuild_db:
        n = rebuild_db_from_enrolled_dir(db, recognizer)
        print(f"\n[Hoàn tất] Đã phục hồi dữ liệu cho {n} sinh viên vào SQLite.")
        return

    if args.import_folder:
        n = import_students_from_folder(
            Path(args.import_folder),
            args.class_name,
            cfg,
            db,
            normalizer,
            detector,
            recognizer,
        )
        print(f"\n[Hoàn tất] Đã nhập thành công {n} sinh viên từ thư mục ảnh!")
        return

    cam_src = args.source if args.source is not None else cfg["camera"]["source"]
    print("\n======================================================================")
    print("  CHẾ ĐỘ THU THẬP DATASET NHANH: QUAY VIDEO 5 GIÂY + TỰ LỌC KEYFRAME NGẦM")
    print("  Nhập MSV -> Quay ngắn 5 giây -> Trích xuất Keyframe tự động ở phía sau!")
    print("======================================================================")

    cam = ThreadedCamera(
        source=cam_src,
        width=int(cfg["camera"]["width"]),
        height=int(cfg["camera"]["height"]),
        target_fps=int(cfg["camera"]["target_fps"]),
        flip_horizontal=bool(cfg["camera"]["flip_horizontal"]),
    ).start()

    kf_queue = AsyncVideoKeyframeQueue(
        cfg=cfg,
        detector=detector,
        recognizer=recognizer,
        db=db,
        on_student_ready=lambda sid_done: print(f"\n  [Xử lý ngầm hoàn tất] ✔ Đã lưu 5 Keyframes chuẩn cho MSV {sid_done}!"),
    )

    try:
        if args.id:
            student = db.get_student(args.id)
            name = args.name or (student or {}).get("full_name")
            if not name:
                print(f"[!] MSV {args.id} không có trong danh sách lớp.")
                return
            cname = args.class_name or (student or {}).get("class_name") or ""
            if args.guided:
                capture_one_student_interactive(cam, normalizer, detector, recognizer, db, cfg, args.id, name, cname)
            else:
                frames_5s, eff_fps = capture_5s_video_clip_interactive(cam, detector, args.id, name, duration_sec=5.0)
                if frames_5s:
                    kf_queue.enqueue(args.id, name, cname, frames_5s, fps=eff_fps)
                    kf_queue.wait_all(timeout=30.0)
            return

        if not db.list_students():
            print("[!] Chưa có danh sách lớp. Hãy chạy: python enroll_app.py --roster danh_sach_lop.xlsx")
            return

        while True:
            students = db.list_students()
            done = sum(1 for s in students if s["num_samples"])
            q_pending = kf_queue.status_snapshot()["pending_count"]
            q_note = f" | Đang tách Keyframe ngầm: {q_pending}" if q_pending else ""
            print(f"\n[Đã xong: {done}/{len(students)} SV{q_note}]")
            sid = input("👉 Nhập MSV để quay 5 giây (hoặc gõ 'q' để thoát): ").strip().upper()
            if not sid or sid in ("Q", "QUIT", "EXIT"):
                break
            student = next((s for s in students if s["student_id"] == sid), None)
            if student is None:
                print(f"  [!] MSV {sid} không có trong danh sách lớp. Vui lòng kiểm tra lại.")
                continue
            name, cname = student["full_name"], student["class_name"] or ""
            print(f"  → {name}")
            if student["num_samples"]:
                again = input("  MSV này đã có dữ liệu khuôn mặt. Quay lại 5s? [y/N]: ").strip().lower()
                if again != "y":
                    continue

            if args.guided:
                ok = capture_one_student_interactive(
                    cam, normalizer, detector, recognizer, db, cfg, sid, name, cname
                )
                if ok:
                    print(f"🎉 Đã lưu thành công sinh viên: {name} ({sid})!")
            else:
                frames_5s, eff_fps = capture_5s_video_clip_interactive(cam, detector, sid, name, duration_sec=5.0)
                if frames_5s:
                    kf_queue.enqueue(sid, name, cname, frames_5s, fps=eff_fps)
                    print(f"🎬 Đã quay xong 5s cho {name} ({sid}) -> Đang tự lọc Keyframe ở phía sau, mời SV tiếp theo!")
                else:
                    print("  [Đã hủy quay video 5s]")

        if kf_queue.status_snapshot()["pending_count"] > 0:
            print("⏳ Đang đợi hoàn tất tách Keyframe cho các video cuối cùng...")
            kf_queue.wait_all(timeout=30.0)
    except KeyboardInterrupt:
        print("\n[Enroll] Đã dừng thu thập.")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
