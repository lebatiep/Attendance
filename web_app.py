"""
CỔNG QUẢN LÝ & KIOSK ĐIỂM DANH KHUÔN MẶT OFFLINE (FASTAPI WEB ERP — CHUẨN GIAO DIỆN USTH)
Hoạt động hoàn toàn Offline 100% (không phụ thuộc Internet, CDN hay mạng LAN/Wi-Fi):
1. Điểm danh trực tiếp qua Camera (Vẫy tay chào chống giả mạo / Nhìn thẳng nhanh) + Đối chiếu cặp ảnh.
2. Thu thập khuôn mặt trực tiếp trên Web có hướng dẫn 5 góc mặt & mũi tên (hoặc tải ảnh rời).
3. Quản lý danh sách lớp: Nhập hàng loạt (Excel .xlsx / Ảnh thẻ / Gói .zip), lọc/tìm nhanh MSV & Họ tên,
   thêm/sửa/xóa lẻ hoặc xóa hàng loạt, xuất danh sách .xlsx & gói chuyển lớp .zip.
4. Tra cứu lịch sử điểm danh theo ngày, điểm danh thủ công và tùy chỉnh trực tiếp tham số Thị giác máy tính.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image, ImageDraw
from pydantic import BaseModel

from enroll_app import (
    POSE_STEPS,
    VIDEO_EXTS,
    AsyncVideoKeyframeQueue,
    _draw_minimal_face_box,
    _draw_pose_guide_overlay,
    _evaluate_pose_step,
    extract_best_keyframes_from_video_file,
    rebuild_db_from_enrolled_dir,
    save_enrolled_samples_to_disk_and_db,
)
from src.camera import ThreadedCamera
from src.config_loader import ENROLLED_DIR, PROJECT_ROOT, SNAPSHOTS_DIR, load_config
from src.database import AttendanceDatabase
from src.geometry_3d import (
    align_face_5pts,
    estimate_distance_pinhole_cm,
    estimate_head_pose_5pts,
)
from src.quality import compute_sharpness_metrics
from src.roster import import_roster
from src.state_machine import AttendancePipelineEngine
from src.ui_renderer import KioskUIRenderer, _get_font

WEB_DIR = PROJECT_ROOT / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)

class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp


app = FastAPI(title="USTH Offline Face Attendance & Class Management")
app.mount("/web", _NoCacheStaticFiles(directory=str(WEB_DIR)), name="web_static")


@app.exception_handler(Exception)
async def _global_json_error(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": f"Lỗi máy chủ: {exc}"})


@dataclass
class LiveEnrollSession:
    active: bool = False
    done: bool = False
    student_id: str = ""
    full_name: str = ""
    class_name: str = ""
    collected: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = field(default_factory=list)
    thumbs: List[np.ndarray] = field(default_factory=list)
    thumb_b64: List[str] = field(default_factory=list)
    base_yaw: float = 0.0
    base_pitch: float = 0.495
    hold_ready_sec: float = 0.0
    last_snap_ts: float = 0.0
    manual_snap_requested: bool = False
    status_hint: str = "Đưa khuôn mặt vào giữa khung hình"
    hint_ok: bool = False
    dist_cm: float = 0.0
    done_until_ts: float = 0.0
    result_message: str = ""


@dataclass
class LiveVideoRecordSession:
    active: bool = False
    cancel_requested: bool = False
    student_id: str = ""
    full_name: str = ""
    class_name: str = ""
    duration_sec: float = 5.0
    start_ts: float = 0.0
    recorded_frames: int = 0
    just_queued_until_ts: float = 0.0
    just_queued_msg: str = ""


def _encode_thumb_b64(bgr_112: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_112, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _render_paused_Placeholder() -> np.ndarray:
    canvas = np.full((540, 960, 3), (32, 26, 20), dtype=np.uint8)
    cv2.rectangle(canvas, (220, 195), (740, 345), (46, 38, 30), -1)
    cv2.rectangle(canvas, (220, 195), (740, 345), (140, 105, 75), 1)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    f1 = _get_font(18, True)
    f2 = _get_font(14, False)
    t1 = "CAMERA ĐANG TẠM DỪNG"
    t2 = "Bấm nút 'Bật Camera' bên dưới để mở luồng nhận diện trực tiếp"
    w1 = int(draw.textlength(t1, font=f1))
    w2 = int(draw.textlength(t2, font=f2))
    draw.text(((960 - w1) // 2, 238), t1, font=f1, fill=(140, 210, 255))
    draw.text(((960 - w2) // 2, 276), t2, font=f2, fill=(205, 215, 225))
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


class WebKioskRuntime:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.db = AttendanceDatabase()
        self.engine = AttendancePipelineEngine(cfg=self.cfg, db=self.db)
        self.renderer = KioskUIRenderer(
            canvas_width=int(self.cfg["app"]["canvas_width"]),
            canvas_height=int(self.cfg["app"]["canvas_height"]),
            video_panel_width=int(self.cfg["app"]["video_panel_width"]),
        )
        self.cam: Optional[ThreadedCamera] = None
        self.camera_paused: bool = False
        self.camera_source_used: str = str(self.cfg["camera"]["source"])
        self.is_synthetic_fallback: bool = False
        self.last_fps: float = 0.0
        self._cam_lock = threading.Lock()
        self._enroll_lock = threading.Lock()
        self._video_rec_lock = threading.Lock()
        self._latest_raw: Optional[np.ndarray] = None
        self.enroll_sess = LiveEnrollSession()
        self.video_rec = LiveVideoRecordSession()
        self.keyframe_queue = AsyncVideoKeyframeQueue(
            cfg=self.cfg,
            detector=self.engine.detector,
            recognizer=self.engine.recognizer,
            db=self.db,
            on_student_ready=self._on_bg_keyframe_student_ready,
        )

    def _on_bg_keyframe_student_ready(self, _student_id: str) -> None:
        self.renderer.invalidate_avatar_cache()
        self.engine.reload_database()

    def start_5s_video_recording(
        self, student_id: str, full_name: str, class_name: str, duration_sec: float = 5.0
    ) -> Dict[str, Any]:
        dur = float(np.clip(duration_sec, 2.0, 10.0))
        self.set_camera_running(True)
        with self._video_rec_lock:
            if self.video_rec.active:
                self.video_rec.cancel_requested = True
            self.video_rec = LiveVideoRecordSession(
                active=True,
                cancel_requested=False,
                student_id=student_id,
                full_name=full_name,
                class_name=class_name,
                duration_sec=dur,
                start_ts=time.perf_counter(),
                recorded_frames=0,
            )
            sess_ref = self.video_rec

        def _record_clip_worker() -> None:
            frames: List[np.ndarray] = []
            t0 = sess_ref.start_ts
            target_interval = 1.0 / 20.0  # ~20 FPS => ~100 frames cho clip 5 giây
            next_tick = t0
            while True:
                now = time.perf_counter()
                if sess_ref.cancel_requested or (now - t0) >= dur:
                    break
                cam = self.ensure_camera()
                if cam is not None:
                    ok_f, raw_f, _, _ = cam.read()
                    if ok_f and raw_f is not None:
                        frames.append(raw_f.copy())
                        with self._video_rec_lock:
                            sess_ref.recorded_frames = len(frames)
                next_tick += target_interval
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(min(sleep_s, 0.05))
                else:
                    next_tick = time.perf_counter()

            canceled = sess_ref.cancel_requested
            actual_dur = max(0.3, time.perf_counter() - t0)
            eff_fps = len(frames) / actual_dur if frames else 15.0
            with self._video_rec_lock:
                sess_ref.active = False
                if not canceled and frames:
                    sess_ref.just_queued_until_ts = time.perf_counter() + 1.8
                    sess_ref.just_queued_msg = (
                        f"Đã thu xong video 5s của {full_name} — Đang tự lọc Keyframe ở phía sau!"
                    )

            if not canceled and frames:
                self.keyframe_queue.enqueue(
                    student_id=student_id,
                    full_name=full_name,
                    class_name=class_name,
                    frames=frames,
                    fps=eff_fps,
                )
            else:
                frames.clear()

        threading.Thread(target=_record_clip_worker, daemon=True, name=f"Rec5s_{student_id}").start()
        return self.video_enroll_status_dict()

    def cancel_5s_video_recording(self) -> Dict[str, Any]:
        with self._video_rec_lock:
            self.video_rec.cancel_requested = True
            self.video_rec.active = False
        return self.video_enroll_status_dict()

    def video_enroll_status_dict(self) -> Dict[str, Any]:
        with self._video_rec_lock:
            vr = self.video_rec
            now = time.perf_counter()
            if vr.active:
                elapsed = max(0.0, min(vr.duration_sec, now - vr.start_ts))
                remain = max(0.0, vr.duration_sec - elapsed)
                prog = min(1.0, elapsed / max(0.1, vr.duration_sec))
            else:
                elapsed = 0.0
                remain = 0.0
                prog = 0.0
            rec_info = {
                "active": vr.active,
                "student_id": vr.student_id,
                "full_name": vr.full_name,
                "duration_sec": vr.duration_sec,
                "elapsed_sec": round(elapsed, 2),
                "remain_sec": round(remain, 1),
                "progress": round(prog, 3),
                "recorded_frames": vr.recorded_frames,
            }
        return {
            "recording": rec_info,
            "queue": self.keyframe_queue.status_snapshot(),
        }

    def ensure_camera(self, preferred_source: Any = None) -> Optional[ThreadedCamera]:
        with self._cam_lock:
            if self.camera_paused:
                return None
            if self.cam is None:
                src = preferred_source if preferred_source is not None else self.cfg["camera"]["source"]
                try:
                    self.cam = ThreadedCamera(
                        source=src,
                        width=int(self.cfg["camera"]["width"]),
                        height=int(self.cfg["camera"]["height"]),
                        target_fps=int(self.cfg["camera"]["target_fps"]),
                        flip_horizontal=bool(self.cfg["camera"]["flip_horizontal"]),
                    ).start()
                    self.camera_source_used = str(src)
                    self.is_synthetic_fallback = str(src).lower().startswith("synthetic")
                except Exception:
                    self.cam = ThreadedCamera(source="synthetic", width=1280, height=720).start()
                    self.camera_source_used = "synthetic"
                    self.is_synthetic_fallback = True
            return self.cam

    def set_camera_running(self, running: bool, source: Any = None) -> Dict[str, Any]:
        with self._cam_lock:
            if not running:
                self.camera_paused = True
                if self.cam is not None:
                    self.cam.stop()
                    self.cam = None
                self.last_fps = 0.0
                return {"running": False, "source": self.camera_source_used}

            self.camera_paused = False
            if source is not None and self.cam is not None:
                self.cam.stop()
                self.cam = None
            if source is not None:
                self.cfg["camera"]["source"] = int(source) if str(source).isdigit() else source

        cam = self.ensure_camera(preferred_source=source)
        return {
            "running": cam is not None,
            "source": self.camera_source_used,
            "is_synthetic": self.is_synthetic_fallback,
        }

    def _draw_web_enroll_viewport(
        self,
        frame_bgr: np.ndarray,
        det: Any,
        active: bool,
        step_idx: int,
        step_tag: str,
        hint_ok: bool,
        caption: str = "",
        rec_progress: Optional[float] = None,
        rec_badge: str = "",
    ) -> np.ndarray:
        """Kết xuất khung ngắm riêng cho Tab Thu thập Khuôn mặt (tách biệt hoàn toàn với Camera Điểm danh)."""
        canvas = cv2.resize(frame_bgr, (1280, 720), interpolation=cv2.INTER_LINEAR)
        sh, sw = frame_bgr.shape[:2]
        sx, sy = 1280.0 / sw, 720.0 / sh

        face_rect: Optional[Tuple[int, int, int, int]] = None
        if det is not None:
            x1, y1, x2, y2 = [int(v * s) for v, s in zip(det.bbox, (sx, sy, sx, sy))]
            face_rect = (x1, y1, x2, y2)
            box_col = (90, 230, 115) if hint_ok else (235, 235, 235)
            _draw_minimal_face_box(canvas, face_rect, box_col)

        if active and step_idx < len(POSE_STEPS):
            _draw_pose_guide_overlay(canvas, step_tag, face_rect, hint_ok)

        if rec_badge:
            ov_top = canvas.copy()
            cv2.rectangle(ov_top, (22, 18), (470, 62), (20, 24, 34), -1)
            cv2.addWeighted(ov_top, 0.76, canvas, 0.24, 0, canvas)
            cv2.circle(canvas, (44, 40), 8, (55, 55, 240), -1, cv2.LINE_AA)
            pil_b = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw_b = ImageDraw.Draw(pil_b)
            draw_b.text((62, 26), rec_badge, font=_get_font(19, True), fill=(248, 250, 252))
            canvas = cv2.cvtColor(np.asarray(pil_b), cv2.COLOR_RGB2BGR)

        if caption:
            pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            font = _get_font(20, True)
            tw = int(draw.textlength(caption, font=font))
            pad_x = 20
            bx1 = max(20, (1280 - tw) // 2 - pad_x)
            bx2 = min(1260, (1280 + tw) // 2 + pad_x)
            by1, by2 = 646, 692
            canvas_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            ov = canvas_bgr.copy()
            cv2.rectangle(ov, (bx1, by1), (bx2, by2), (20, 24, 34), -1)
            cv2.addWeighted(ov, 0.72, canvas_bgr, 0.28, 0, canvas_bgr)
            pil_img = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            txt_col = (110, 245, 140) if hint_ok else (245, 247, 250)
            draw.text(((1280 - tw) // 2, by1 + 9), caption, font=font, fill=txt_col)
            canvas = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

        if rec_progress is not None:
            p_clamped = float(np.clip(rec_progress, 0.0, 1.0))
            cv2.rectangle(canvas, (0, 710), (1280, 720), (40, 45, 56), -1)
            cv2.rectangle(canvas, (0, 710), (int(1280 * p_clamped), 720), (90, 230, 115), -1)

        return cv2.resize(canvas, (960, 540), interpolation=cv2.INTER_AREA)

    def process_enroll_frame(self, raw_frame: np.ndarray, dt: float) -> np.ndarray:
        """Xử lý khung hình dành riêng cho Camera Thu thập trên Web (/enroll_feed)."""
        proc = self.engine.normalizer.apply(raw_frame) if self.engine.clahe_enabled else raw_frame
        dets = self.engine.detector.detect(proc)
        primary = dets[0] if dets else None

        with self._video_rec_lock:
            vr = self.video_rec
            vr_active = vr.active
            now = time.perf_counter()
            if vr_active:
                elapsed = max(0.0, now - vr.start_ts)
                remain = max(0.0, vr.duration_sec - elapsed)
                prog = min(1.0, elapsed / max(0.1, vr.duration_sec))
                rec_badge = f"REC • Còn {remain:0.1f}s / {vr.duration_sec:0.0f}s  ({vr.student_id})"
                rec_caption = f"{vr.full_name} — Nhìn camera & xoay nhẹ mặt tự nhiên trong 5 giây"
            else:
                prog = None
                rec_badge = ""
                rec_caption = vr.just_queued_msg if (now < vr.just_queued_until_ts) else ""

        if vr_active:
            return self._draw_web_enroll_viewport(
                proc,
                det=primary,
                active=False,
                step_idx=0,
                step_tag="rec_5s",
                hint_ok=primary is not None,
                caption=rec_caption,
                rec_progress=prog,
                rec_badge=rec_badge,
            )

        with self._enroll_lock:
            is_manual_active = self.enroll_sess.active

        if not is_manual_active:
            return self._draw_web_enroll_viewport(
                proc,
                det=primary,
                active=False,
                step_idx=0,
                step_tag="standby",
                hint_ok=bool(rec_caption),
                caption=rec_caption,
            )

        with self._enroll_lock:
            sess = self.enroll_sess

            step_idx = len(sess.collected)
            if step_idx >= len(POSE_STEPS):
                sess.active = False
                return self._draw_web_enroll_viewport(
                    proc, det=primary, active=False, step_idx=0, step_tag="done", hint_ok=True
                )

            step_tag, _, step_short = POSE_STEPS[step_idx]
            min_lap = float(self.cfg["quality"].get("min_laplacian_var", 32.0))
            interval_sec = float(self.cfg["enrollment"].get("auto_capture_interval_sec", 0.65))
            focal_px = float(self.cfg["geometry_pinhole"].get("focal_length_px", 640.0))
            face_w_cm = float(self.cfg["geometry_pinhole"].get("avg_face_width_cm", 15.0))

            hint_ok = False
            hint_msg = "Đưa khuôn mặt vào giữa khung hình"
            dist_cm = 0.0
            aligned_curr: Optional[np.ndarray] = None
            curr_pose = None

            if primary is not None:
                dist_cm = estimate_distance_pinhole_cm(primary.width, proc.shape[1], focal_px, face_w_cm)
                curr_pose = estimate_head_pose_5pts(primary.landmarks, max_yaw_asymmetry=0.50)
                aligned_curr = align_face_5pts(proc, primary.landmarks)
                lap_var, _ = compute_sharpness_metrics(aligned_curr)

                if dist_cm > 165.0:
                    hint_msg = "Ngồi hơi xa — Tiến lại gần camera (~65–95 cm)"
                    sess.hold_ready_sec = 0.0
                elif dist_cm < 35.0:
                    hint_msg = "Ngồi quá sát — Lùi nhẹ ra một chút"
                    sess.hold_ready_sec = 0.0
                elif lap_var < min_lap:
                    hint_msg = "Giữ yên đầu để lấy nét..."
                    sess.hold_ready_sec = 0.0
                else:
                    matched, feedback = _evaluate_pose_step(
                        step_tag, curr_pose, base_yaw=sess.base_yaw, base_pitch=sess.base_pitch
                    )
                    hint_msg = feedback
                    if matched:
                        hint_ok = True
                        sess.hold_ready_sec += dt
                    else:
                        sess.hold_ready_sec = 0.0
            else:
                sess.hold_ready_sec = 0.0

            sess.status_hint = hint_msg
            sess.hint_ok = hint_ok
            sess.dist_cm = dist_cm

            now = time.perf_counter()
            manual_snap = sess.manual_snap_requested and primary is not None and aligned_curr is not None
            sess.manual_snap_requested = False
            auto_snap = (
                hint_ok
                and sess.hold_ready_sec >= 0.25
                and (now - sess.last_snap_ts) >= interval_sec
                and primary is not None
                and aligned_curr is not None
            )

            if manual_snap or auto_snap:
                assert primary is not None and aligned_curr is not None
                if step_tag == "frontal" and curr_pose is not None:
                    sess.base_yaw = float(np.clip(curr_pose.signed_yaw, -0.09, 0.09))
                    sess.base_pitch = float(np.clip(curr_pose.pitch_ratio, 0.41, 0.58))
                sess.collected.append((step_tag, aligned_curr.copy(), raw_frame.copy(), primary.bbox.tolist()))
                sess.thumbs.append(aligned_curr.copy())
                sess.thumb_b64.append(_encode_thumb_b64(aligned_curr))
                sess.last_snap_ts = now
                sess.hold_ready_sec = 0.0

                if len(sess.collected) >= len(POSE_STEPS):
                    cnt = save_enrolled_samples_to_disk_and_db(
                        sess.student_id,
                        sess.full_name,
                        sess.class_name,
                        sess.collected,
                        self.engine.recognizer,
                        self.db,
                    )
                    self.renderer.invalidate_avatar_cache()
                    self.engine.reload_database()
                    sess.active = False
                    sess.done = True
                    sess.done_until_ts = now + 1.8
                    sess.result_message = f"Đã lưu đủ {cnt} góc mặt cho {sess.full_name} ({sess.student_id})!"
                    sess.status_hint = sess.result_message
                    sess.hint_ok = True

            cur_idx = len(sess.collected)
            if cur_idx < len(POSE_STEPS):
                cur_tag, _, cur_short = POSE_STEPS[cur_idx]
                caption = f"[{cur_idx + 1}/{len(POSE_STEPS)}] {cur_short}  —  {sess.status_hint}"
                is_active_now = True
            else:
                cur_tag = "done"
                caption = "Hoàn tất thu thập 5/5 góc mặt!"
                is_active_now = False

            return self._draw_web_enroll_viewport(
                proc,
                det=primary,
                active=is_active_now,
                step_idx=cur_idx,
                step_tag=cur_tag,
                hint_ok=sess.hint_ok,
                caption=caption,
            )

    def enroll_status_dict(self) -> Dict[str, Any]:
        with self._enroll_lock:
            s = self.enroll_sess
            idx = len(s.collected)
            if idx < len(POSE_STEPS):
                tag, instr, short_lbl = POSE_STEPS[idx]
            else:
                tag, instr, short_lbl = "done", "Hoàn tất 5/5 góc mặt", "Hoàn tất"
            return {
                "active": s.active,
                "done": s.done,
                "student_id": s.student_id,
                "full_name": s.full_name,
                "class_name": s.class_name,
                "step_idx": idx,
                "total_steps": len(POSE_STEPS),
                "step_tag": tag,
                "step_short": short_lbl,
                "instruction": instr,
                "status_hint": s.status_hint,
                "hint_ok": s.hint_ok,
                "distance_cm": round(s.dist_cm, 1),
                "thumbs": list(s.thumb_b64),
                "result_message": s.result_message,
            }


runtime: Optional[WebKioskRuntime] = None


def get_runtime() -> WebKioskRuntime:
    global runtime
    if runtime is None:
        runtime = WebKioskRuntime()
    return runtime


# ------------------------------------------------------------------------------
# GIAO DIỆN CHÍNH & LUỒNG VIDEO MJPEG
# ------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index_page() -> Response:
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            str(index_file),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    return HTMLResponse("<h1>Missing web/index.html</h1>", status_code=500)


def _attendance_mjpeg_generator():
    """Luồng MJPEG dành riêng cho Tab 1: Điểm danh Hôm nay (/video_feed)."""
    rt = get_runtime()
    paused_jpg: Optional[bytes] = None

    while True:
        cam = rt.ensure_camera()
        if cam is None:
            if paused_jpg is None:
                ph = _render_paused_Placeholder()
                ok_e, jpg_p = cv2.imencode(".jpg", ph, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                paused_jpg = jpg_p.tobytes() if ok_e else b""
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + paused_jpg + b"\r\n"
            time.sleep(0.25)
            continue

        ok, frame, dt, fps = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        rt._latest_raw = frame
        rt.last_fps = fps

        out = rt.engine.process_frame(frame, dt=dt, fps=fps)
        vis_frame = rt.renderer.render_web_viewport(out, debug_overlay=rt.engine.debug_overlay)

        ret, jpg = cv2.imencode(".jpg", vis_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"


def _enroll_mjpeg_generator():
    """Luồng MJPEG dành riêng cho Tab 2: Thu thập Khuôn mặt (/enroll_feed) — không chạy điểm danh."""
    rt = get_runtime()
    paused_jpg: Optional[bytes] = None

    while True:
        cam = rt.ensure_camera()
        if cam is None:
            if paused_jpg is None:
                ph = _render_paused_Placeholder()
                ok_e, jpg_p = cv2.imencode(".jpg", ph, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                paused_jpg = jpg_p.tobytes() if ok_e else b""
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + paused_jpg + b"\r\n"
            time.sleep(0.25)
            continue

        ok, frame, dt, fps = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        rt._latest_raw = frame
        rt.last_fps = fps

        vis_frame = rt.process_enroll_frame(frame, dt=dt)
        ret, jpg = cv2.imencode(".jpg", vis_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if not ret:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    return StreamingResponse(
        _attendance_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/enroll_feed")
def enroll_feed() -> StreamingResponse:
    return StreamingResponse(
        _enroll_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ------------------------------------------------------------------------------
# PHỤC VỤ ẢNH HỒ SƠ GỐC & ẢNH SNAPSHOT ĐIỂM DANH AN TOÀN OFFLINE
# ------------------------------------------------------------------------------
def _safe_sid(sid: str) -> str:
    clean = re.sub(r"[^A-Z0-9_-]", "", sid.strip().upper())
    if not clean:
        raise HTTPException(status_code=400, detail="Mã sinh viên không hợp lệ.")
    return clean


@app.get("/api/photos/avatar/{student_id}")
def api_get_avatar(student_id: str) -> Response:
    rt = get_runtime()
    sid = _safe_sid(student_id)
    st = rt.db.get_student(sid)
    candidates: List[Path] = []
    if st and st.get("avatar_path"):
        candidates.append(Path(st["avatar_path"]))
    stu_dir = ENROLLED_DIR / sid
    if stu_dir.is_dir():
        candidates.extend(sorted(stu_dir.glob("aligned_*.jpg")))
    for p in candidates:
        if p.is_file():
            return FileResponse(str(p), media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Chưa có ảnh hồ sơ.")


@app.get("/api/photos/sample/{student_id}/{filename}")
def api_get_sample_photo(student_id: str, filename: str) -> Response:
    sid = _safe_sid(student_id)
    safe_name = Path(filename).name
    target = (ENROLLED_DIR / sid / safe_name).resolve()
    if not str(target).startswith(str((ENROLLED_DIR / sid).resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
    return FileResponse(str(target), media_type="image/jpeg")


@app.get("/api/photos/snapshot/{filename}")
def api_get_snapshot_photo(filename: str) -> Response:
    safe_name = Path(filename).name
    target = (SNAPSHOTS_DIR / safe_name).resolve()
    if not str(target).startswith(str(SNAPSHOTS_DIR.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh điểm danh.")
    return FileResponse(str(target), media_type="image/jpeg")


# ------------------------------------------------------------------------------
# TỔNG HỢP DỮ LIỆU DASHBOARD & ĐIỀU KHIỂN CAMERA / THAM SỐ CV
# ------------------------------------------------------------------------------
def _serialize_student(s: Dict[str, Any]) -> Dict[str, Any]:
    sid = s["student_id"]
    stu_dir = ENROLLED_DIR / sid
    sample_urls: List[str] = []
    if stu_dir.is_dir():
        for p in sorted(stu_dir.glob("aligned_*.jpg")):
            sample_urls.append(f"/api/photos/sample/{sid}/{p.name}")
    has_avatar = bool(sample_urls) or (bool(s.get("avatar_path")) and Path(str(s["avatar_path"])).is_file())
    return {
        "student_id": sid,
        "full_name": s["full_name"],
        "class_name": s.get("class_name") or "",
        "created_at": s.get("created_at") or "",
        "num_samples": int(s.get("num_samples") or 0),
        "last_checkin_time": s.get("last_checkin_time"),
        "best_score": round(float(s["best_score"]), 4) if s.get("best_score") is not None else None,
        "avatar_url": f"/api/photos/avatar/{sid}" if has_avatar else "",
        "sample_urls": sample_urls,
    }


def _serialize_log(lg: Dict[str, Any]) -> Dict[str, Any]:
    sid = lg["student_id"]
    snap_str = str(lg.get("snapshot_path") or "")
    snap_url = ""
    if snap_str:
        sp = Path(snap_str)
        if sp.is_file():
            snap_url = f"/api/photos/snapshot/{sp.name}"
    av_path = str(lg.get("avatar_path") or "")
    has_av = (bool(av_path) and Path(av_path).is_file()) or (ENROLLED_DIR / sid).is_dir()
    return {
        "id": lg.get("id") or lg.get("log_id"),
        "session_date": lg["session_date"],
        "student_id": sid,
        "full_name": lg.get("full_name") or sid,
        "class_name": lg.get("class_name") or "",
        "checkin_time": lg["checkin_time"],
        "cosine_score": round(float(lg.get("cosine_score") or 0.0), 4),
        "distance_cm": round(float(lg.get("distance_cm") or 0.0), 1),
        "greeting_type": lg.get("greeting_type") or "HAND_WAVE",
        "snapshot_url": snap_url,
        "avatar_url": f"/api/photos/avatar/{sid}" if has_av else "",
    }


@app.get("/api/dashboard")
def api_get_dashboard(session_date: Optional[str] = Query(default=None)) -> JSONResponse:
    rt = get_runtime()
    today_str = datetime.now().strftime("%Y-%m-%d")
    target_date = session_date or today_str

    raw_students = rt.db.list_students(session_date=target_date)
    raw_logs = rt.db.get_session_logs(session_date=target_date, limit=2000)
    dates = rt.db.list_session_dates(limit=60)

    students = [_serialize_student(s) for s in raw_students]
    logs = [_serialize_log(lg) for lg in raw_logs]

    return JSONResponse(
        {
            "today": today_str,
            "selected_date": target_date,
            "session_name": str(rt.cfg["app"].get("session_name", "Lớp Thị giác Máy tính")),
            "camera": {
                "running": (not rt.camera_paused) and (rt.cam is not None),
                "paused": rt.camera_paused,
                "source": rt.camera_source_used,
                "is_synthetic": rt.is_synthetic_fallback,
                "fps": round(rt.last_fps, 1),
            },
            "cv_state": {
                "greeting_mode": rt.engine.greeting_analyzer.mode,
                "clahe_enabled": rt.engine.clahe_enabled,
                "detector_type": rt.engine.detector.detector_type.upper(),
                "debug_overlay": rt.engine.debug_overlay,
                "bg_wakeup_enabled": rt.engine.bg_wakeup_enabled,
                "cosine_threshold": round(float(rt.engine.recognizer.cosine_threshold), 3),
                "cooldown_seconds": int(rt.cfg["recognition"].get("cooldown_seconds", 300)),
                "min_dist_cm": float(rt.cfg["geometry_pinhole"].get("min_checkin_dist_cm", 40.0)),
                "max_dist_cm": float(rt.cfg["geometry_pinhole"].get("max_checkin_dist_cm", 145.0)),
                "focal_length_px": round(float(rt.cfg["geometry_pinhole"].get("focal_length_px", 640.0)), 1),
                "sound_enabled": bool(rt.cfg["app"].get("sound_enabled", True)),
                "save_snapshots": bool(rt.cfg["app"].get("save_snapshots", True)),
                "enrolled_vectors": rt.engine.recognizer.enrolled_vector_count,
                "enrolled_students": rt.engine.recognizer.enrolled_student_count,
            },
            "students": students,
            "attendance": logs,
            "session_dates": dates,
            "enroll_session": rt.enroll_status_dict(),
        }
    )


class CameraControlPayload(BaseModel):
    running: bool = True
    source: Optional[str] = None


@app.post("/api/camera/control")
def api_camera_control(payload: CameraControlPayload) -> Dict[str, Any]:
    rt = get_runtime()
    state = rt.set_camera_running(payload.running, source=payload.source)
    msg = "Đã bật Camera trực tiếp." if state["running"] else "Đã tạm dừng Camera."
    if state.get("is_synthetic") and payload.running and str(payload.source or "0") != "synthetic":
        msg = "Không mở được Webcam vật lý (có thể đang bận) — Đã chuyển sang luồng giả lập."
    return {"message": msg, **state}


@app.post("/api/toggle_mode")
def api_toggle_mode() -> Dict[str, str]:
    rt = get_runtime()
    m = rt.engine.toggle_greeting_mode()
    vi = "Vẫy tay chào (Chống giả mạo)" if m == "HAND_WAVE" else "Nhìn thẳng nhanh (0.55s)"
    return {"mode": m, "message": f"Đã chuyển chế độ sang: {vi}"}


@app.post("/api/toggle_debug")
def api_toggle_debug() -> Dict[str, object]:
    rt = get_runtime()
    d = rt.engine.toggle_debug_overlay()
    return {"debug_overlay": d, "message": f"Lớp phủ Debug CV: {'BẬT' if d else 'TẮT'}"}


@app.post("/api/toggle_clahe")
def api_toggle_clahe() -> Dict[str, object]:
    rt = get_runtime()
    c = rt.engine.toggle_clahe()
    return {"clahe_enabled": c, "message": f"Cân bằng sáng YCbCr-CLAHE: {'BẬT' if c else 'TẮT'}"}


@app.post("/api/toggle_detector")
def api_toggle_detector() -> Dict[str, str]:
    rt = get_runtime()
    dt_name = rt.engine.toggle_detector_type()
    return {"detector_type": dt_name.upper(), "message": f"Đã chuyển bộ phát hiện sang: {dt_name.upper()}"}


@app.post("/api/calibrate_70cm")
def api_calibrate_70cm() -> Dict[str, object]:
    rt = get_runtime()
    fx = rt.engine.calibrate_focal_at_70cm()
    if fx is None:
        raise HTTPException(
            status_code=400,
            detail="Chưa thấy khuôn mặt đủ rõ trước camera. Hãy ngồi cách ~70 cm rồi bấm hiệu chuẩn!",
        )
    return {"focal_length_px": round(fx, 1), "message": f"Đã hiệu chuẩn tiêu cự f_x = {fx:.1f} px ở cự ly 70 cm!"}


class CVSettingsPayload(BaseModel):
    session_name: Optional[str] = None
    cosine_threshold: Optional[float] = None
    cooldown_seconds: Optional[int] = None
    min_dist_cm: Optional[float] = None
    max_dist_cm: Optional[float] = None
    bg_wakeup_enabled: Optional[bool] = None
    sound_enabled: Optional[bool] = None
    save_snapshots: Optional[bool] = None


@app.post("/api/settings")
def api_update_settings(payload: CVSettingsPayload) -> Dict[str, str]:
    rt = get_runtime()
    if payload.session_name is not None:
        rt.cfg["app"]["session_name"] = payload.session_name.strip() or "Lớp Thị giác Máy tính"
    if payload.cosine_threshold is not None:
        val = float(np.clip(payload.cosine_threshold, 0.20, 0.85))
        rt.cfg["recognition"]["cosine_threshold"] = val
        rt.engine.recognizer.cosine_threshold = val
    if payload.cooldown_seconds is not None:
        cd = max(5, min(86400, int(payload.cooldown_seconds)))
        rt.cfg["recognition"]["cooldown_seconds"] = cd
    if payload.min_dist_cm is not None:
        rt.cfg["geometry_pinhole"]["min_checkin_dist_cm"] = max(15.0, float(payload.min_dist_cm))
    if payload.max_dist_cm is not None:
        rt.cfg["geometry_pinhole"]["max_checkin_dist_cm"] = max(50.0, float(payload.max_dist_cm))
    if payload.bg_wakeup_enabled is not None:
        rt.engine.bg_wakeup_enabled = bool(payload.bg_wakeup_enabled)
        rt.cfg["preprocessing"]["enable_bg_wakeup"] = bool(payload.bg_wakeup_enabled)
    if payload.sound_enabled is not None:
        rt.cfg["app"]["sound_enabled"] = bool(payload.sound_enabled)
    if payload.save_snapshots is not None:
        rt.cfg["app"]["save_snapshots"] = bool(payload.save_snapshots)
    rt.engine.reload_database()
    return {"message": "Đã áp dụng cấu hình hệ thống thành công."}


# ------------------------------------------------------------------------------
# QUẢN LÝ SINH VIÊN (CRUD, NHẬP HÀNG LOẠT EXCEL / ẢNH / ZIP, XUẤT GÓI LỚP)
# ------------------------------------------------------------------------------
@app.get("/api/students")
def api_list_students() -> JSONResponse:
    rt = get_runtime()
    return JSONResponse([_serialize_student(s) for s in rt.db.list_students()])


class StudentUpsertPayload(BaseModel):
    student_id: str
    full_name: str
    class_name: str = ""


@app.post("/api/students")
def api_upsert_student(payload: StudentUpsertPayload) -> Dict[str, Any]:
    rt = get_runtime()
    sid = _safe_sid(payload.student_id)
    name = payload.full_name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Vui lòng nhập Họ và tên sinh viên.")
    cname = payload.class_name.strip()
    rt.db.upsert_student(sid, name, cname)
    meta_file = ENROLLED_DIR / sid / "meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            meta["full_name"] = name
            meta["class_name"] = cname
            meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    rt.engine.reload_database()
    return {"message": f"Đã lưu thông tin sinh viên {name} ({sid}).", "student_id": sid}


def _remove_student_files(sid: str) -> None:
    stu_dir = ENROLLED_DIR / sid
    if stu_dir.is_dir():
        shutil.rmtree(stu_dir, ignore_errors=True)


@app.delete("/api/students/{student_id}")
def api_delete_student(student_id: str) -> Dict[str, object]:
    rt = get_runtime()
    sid = _safe_sid(student_id)
    deleted = rt.db.delete_student(sid)
    _remove_student_files(sid)
    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {"deleted": deleted, "message": f"Đã xóa sinh viên {sid}."}


class BulkDeletePayload(BaseModel):
    student_ids: List[str]


@app.post("/api/students/bulk_delete")
def api_bulk_delete_students(payload: BulkDeletePayload) -> Dict[str, object]:
    rt = get_runtime()
    sids = [_safe_sid(s) for s in payload.student_ids if s and s.strip()]
    deleted_cnt = rt.db.bulk_delete_students(sids)
    for sid in sids:
        _remove_student_files(sid)
    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {"deleted_count": deleted_cnt, "message": f"Đã xóa {deleted_cnt} sinh viên đã chọn."}


@app.post("/api/import_roster")
def api_import_roster(file: UploadFile = File(...), default_class: str = Form("")) -> Dict[str, str]:
    rt = get_runtime()
    try:
        count = import_roster(rt.db, file.file, default_class=default_class.strip())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được file Excel: {exc}")
    rt.engine.reload_database()
    return {"message": f"Đã nạp {count} sinh viên từ danh sách lớp Excel."}


def _parse_sid_and_name_from_label(raw_label: str) -> Tuple[str, str]:
    text = raw_label.strip()
    for sep in ("_", "-", " - "):
        if sep in text:
            parts = text.split(sep, 1)
            cand_sid = re.sub(r"[^A-Z0-9_-]", "", parts[0].strip().upper())
            cand_name = parts[1].replace("_", " ").strip()
            if cand_sid:
                return cand_sid, cand_name
    # Loại bỏ hậu tố kiểu (1), _01 nếu chỉ có MSV
    m = re.match(r"^([A-Za-z0-9]+)", text)
    sid = m.group(1).upper() if m else re.sub(r"[^A-Z0-9_-]", "", text.upper())
    return sid, ""


@app.post("/api/bulk_import")
async def api_bulk_import(
    files: List[UploadFile] = File(...),
    default_class: str = Form(""),
    force_class: bool = Form(False),
) -> Dict[str, Any]:
    """
    Nhập hàng loạt thông minh:
    - Chấp nhận cùng lúc file Excel (.xlsx), gói nén (.zip) và nhiều ảnh thẻ (.jpg/.png/.webp).
    - Tự động khớp MSV với danh sách lớp để điền Họ tên & Lớp, căn chỉnh 5 điểm mốc 112x112 và trích xuất SFace 128-D.
    """
    rt = get_runtime()
    def_cls = default_class.strip()
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    roster_added = 0
    face_enrolled = 0
    errors: List[str] = []
    grouped_images: Dict[str, Tuple[str, List[bytes]]] = {}

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # Bước 1: Đọc toàn bộ file Excel trước để có danh sách MSV -> Họ tên
        pending_other: List[Tuple[str, bytes]] = []
        for uf in files:
            fname = Path(uf.filename or "file").name
            raw = await uf.read()
            if not raw:
                continue
            ext = Path(fname).suffix.lower()
            if ext == ".xlsx":
                try:
                    cnt = import_roster(rt.db, io.BytesIO(raw), default_class=def_cls)
                    roster_added += cnt
                except Exception as exc:
                    errors.append(f"{fname}: {exc}")
            else:
                pending_other.append((fname, raw))

        # Bước 2: Giải nén .zip & gom ảnh / video ngắn 5s (.mp4/.mov/.avi/.webm)
        grouped_videos: Dict[str, Tuple[str, List[Path]]] = {}
        for fname, raw in pending_other:
            ext = Path(fname).suffix.lower()
            if ext in img_exts:
                sid, parsed_name = _parse_sid_and_name_from_label(Path(fname).stem)
                if not sid:
                    errors.append(f"{fname}: Không nhận diện được MSV từ tên file.")
                    continue
                prev_name, lst = grouped_images.get(sid, ("", []))
                grouped_images[sid] = (prev_name or parsed_name, lst + [raw])
            elif ext in VIDEO_EXTS:
                sid, parsed_name = _parse_sid_and_name_from_label(Path(fname).stem)
                if not sid:
                    errors.append(f"{fname}: Không nhận diện được MSV từ tên video.")
                    continue
                vpath = tmp_dir / f"vid_{sid}_{len(grouped_videos)}_{fname}"
                vpath.write_bytes(raw)
                prev_name, vlst = grouped_videos.get(sid, ("", []))
                grouped_videos[sid] = (prev_name or parsed_name, vlst + [vpath])
            elif ext == ".zip":
                zpath = tmp_dir / fname
                zpath.write_bytes(raw)
                extract_dir = tmp_dir / f"unz_{Path(fname).stem}"
                try:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        zf.extractall(extract_dir)
                except Exception as exc:
                    errors.append(f"{fname}: File ZIP lỗi ({exc})")
                    continue

                # Tìm Excel bên trong ZIP (nếu có)
                for xfile in sorted(extract_dir.rglob("*.xlsx")):
                    if xfile.name.startswith("~$"):
                        continue
                    try:
                        roster_added += import_roster(rt.db, xfile, default_class=def_cls)
                    except Exception:
                        pass

                # Kiểm tra xem có phải gói chuyển lớp chứa enrolled_faces/<SID>/meta.json không
                handled_dirs = set()
                for meta_p in sorted(extract_dir.rglob("meta.json")):
                    sdir = meta_p.parent
                    try:
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        sid = _safe_sid(meta["student_id"])
                        st_db = rt.db.get_student(sid)
                        name = meta.get("full_name") or (st_db or {}).get("full_name") or sid
                        cname = def_cls if (force_class and def_cls) else (meta.get("class_name") or (st_db or {}).get("class_name") or def_cls)

                        dest_dir = ENROLLED_DIR / sid
                        if dest_dir.exists():
                            shutil.rmtree(dest_dir, ignore_errors=True)
                        shutil.copytree(sdir, dest_dir)
                        meta["class_name"] = cname
                        (dest_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

                        embs = []
                        avatar = ""
                        for al_p in sorted(dest_dir.glob("aligned_*.jpg")):
                            im = cv2.imdecode(np.fromfile(str(al_p), dtype=np.uint8), cv2.IMREAD_COLOR)
                            if im is not None:
                                if not avatar:
                                    avatar = str(al_p)
                                embs.append((al_p.stem, rt.engine.recognizer.extract_embedding(im)))
                        if embs:
                            rt.db.upsert_student(sid, name, cname, avatar_path=avatar)
                            rt.db.save_student_embeddings(sid, embs, replace_existing=True)
                            face_enrolled += 1
                            handled_dirs.add(sdir.resolve())
                    except Exception as exc:
                        errors.append(f"{sdir.name}: {exc}")

                # Các ảnh hoặc video ngắn 5s còn lại trong ZIP (thư mục <MSV>_<Tên>/* hoặc file lẻ <MSV>.mp4 / <MSV>.jpg)
                for img_p in sorted(extract_dir.rglob("*")):
                    if not img_p.is_file():
                        continue
                    ext_p = img_p.suffix.lower()
                    if ext_p not in img_exts and ext_p not in VIDEO_EXTS:
                        continue
                    if any(hd in img_p.resolve().parents for hd in handled_dirs):
                        continue
                    if img_p.name.startswith("raw_") or img_p.name.startswith("aligned_"):
                        continue
                    parent_label = img_p.parent.name if img_p.parent != extract_dir else ""
                    sid, parsed_name = _parse_sid_and_name_from_label(parent_label or img_p.stem)
                    if not sid:
                        continue
                    if ext_p in VIDEO_EXTS:
                        prev_name, vlst = grouped_videos.get(sid, ("", []))
                        grouped_videos[sid] = (prev_name or parsed_name, vlst + [img_p])
                    else:
                        prev_name, lst = grouped_images.get(sid, ("", []))
                        grouped_images[sid] = (prev_name or parsed_name, lst + [img_p.read_bytes()])

        # Bước 3a: Tự động chọn 5 Keyframes chuẩn nhất cho các video ngắn (.mp4/.mov/.avi/.webm)
        for sid, (parsed_name, vid_paths) in grouped_videos.items():
            st_db = rt.db.get_student(sid)
            name = (st_db or {}).get("full_name") or parsed_name or sid
            existing_cls = (st_db or {}).get("class_name") or ""
            cname = def_cls if (force_class and def_cls) else (existing_cls or def_cls)
            kfs: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = []
            for vp in vid_paths[:2]:
                kfs.extend(
                    extract_best_keyframes_from_video_file(
                        vp, rt.engine.normalizer, rt.engine.detector, rt.cfg, num_keyframes=5
                    )
                )
                if len(kfs) >= 5:
                    break
            if kfs:
                save_enrolled_samples_to_disk_and_db(sid, name, cname, kfs[:5], rt.engine.recognizer, rt.db)
                face_enrolled += 1
                grouped_images.pop(sid, None)
            else:
                errors.append(f"{sid} ({name}): Không tìm thấy khuôn mặt rõ trong video.")

        # Bước 3b: Phát hiện khuôn mặt & trích xuất SFace 128-D cho toàn bộ nhóm ảnh
        for sid, (parsed_name, raw_imgs) in grouped_images.items():
            st_db = rt.db.get_student(sid)
            name = (st_db or {}).get("full_name") or parsed_name or sid
            existing_cls = (st_db or {}).get("class_name") or ""
            cname = def_cls if (force_class and def_cls) else (existing_cls or def_cls)

            samples: List[Tuple[str, np.ndarray, np.ndarray, List[float]]] = []
            for idx, content in enumerate(raw_imgs[:8], start=1):
                arr = np.frombuffer(content, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                proc = rt.engine.normalizer.apply(bgr)
                dets = rt.engine.detector.detect(proc)
                if not dets:
                    continue
                best = dets[0]
                aligned = align_face_5pts(proc, best.landmarks)
                samples.append((f"import_{idx:02d}", aligned, bgr, best.bbox.tolist()))

            if samples:
                save_enrolled_samples_to_disk_and_db(
                    sid, name, cname, samples, rt.engine.recognizer, rt.db
                )
                face_enrolled += 1
            else:
                errors.append(f"{sid} ({name}): Không tìm thấy khuôn mặt rõ trong ảnh.")

        if force_class and def_cls:
            for st in rt.db.list_students():
                rt.db.upsert_student(st["student_id"], st["full_name"], def_cls)

    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {
        "message": f"Hoàn tất nhập dữ liệu: {roster_added} dòng danh sách Excel, {face_enrolled} hồ sơ khuôn mặt.",
        "report": {
            "roster_imported": roster_added,
            "enrolled_with_face": face_enrolled,
            "errors": errors,
        },
    }


@app.get("/api/template_xlsx")
def api_download_template_xlsx() -> Response:
    wb = Workbook()
    ws = wb.active
    ws.title = "DanhSachLop"
    ws.merge_cells("A1:C1")
    ws["A1"] = "DANH SÁCH SINH VIÊN (FILE MẪU NHẬP HỆ THỐNG ĐIỂM DANH)"
    ws["A1"].font = Font(name="Segoe UI", size=12, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill(start_color="20328F", end_color="20328F", fill_type="solid")
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26

    headers = ["STT", "MSV", "Họ và tên"]
    ws.append(headers)
    for col_i in range(1, 4):
        c = ws.cell(row=2, column=col_i)
        c.font = Font(name="Segoe UI", size=10, bold=True, color="111827")
        c.fill = PatternFill(start_color="DCE6F9", end_color="DCE6F9", fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center")

    ws.append([1, "23BA14282", "Lê Bá Tiệp"])
    ws.append([2, "23BA14001", "Nguyễn Văn An"])
    ws.append([3, "23BA14002", "Trần Thị Bình"])
    for col_l, width in zip(("A", "B", "C"), (8, 18, 30)):
        ws.column_dimensions[col_l].width = width

    buf = io.BytesIO()
    wb.save(buf)
    return Response(
        content=buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="DanhSachLop_Mau_USTH.xlsx"'},
    )


class ExportStudentsPayload(BaseModel):
    format: str = "xlsx"  # "xlsx" | "zip"
    student_ids: Optional[List[str]] = None


def _build_roster_workbook_bytes(students: List[Dict[str, Any]]) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "DanhSachSinhVien"
    headers = ["STT", "MSV", "Họ và tên", "Số mẫu Face ID", "Trạng thái hồ sơ"]
    ws.append(headers)
    for col_i in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_i)
        c.font = Font(name="Segoe UI", size=10, bold=True, color="111827")
        c.fill = PatternFill(start_color="DCE6F9", end_color="DCE6F9", fill_type="solid")
    for idx, s in enumerate(students, start=1):
        ns = int(s.get("num_samples") or 0)
        ws.append([idx, s["student_id"], s["full_name"], ns, "Đã có Face ID" if ns > 0 else "Chưa thu thập"])
    for col_l, width in zip(("A", "B", "C", "D", "E"), (8, 18, 30, 16, 18)):
        ws.column_dimensions[col_l].width = width
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@app.post("/api/students/export")
def api_export_students(payload: ExportStudentsPayload) -> Response:
    rt = get_runtime()
    all_st = rt.db.list_students()
    if payload.student_ids:
        wanted = {s.strip().upper() for s in payload.student_ids}
        selected = [s for s in all_st if s["student_id"] in wanted]
    else:
        selected = all_st

    xlsx_bytes = _build_roster_workbook_bytes(selected)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if payload.format.lower() == "xlsx":
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="DanhSach_SinhVien_{ts}.xlsx"'},
        )

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("DanhSach_SinhVien.xlsx", xlsx_bytes)
        for s in selected:
            sid = s["student_id"]
            sdir = ENROLLED_DIR / sid
            if sdir.is_dir():
                for fpath in sorted(sdir.iterdir()):
                    if fpath.is_file():
                        zf.write(fpath, arcname=f"enrolled_faces/{sid}/{fpath.name}")
    return Response(
        content=zbuf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="GoiDuLieu_FaceID_{ts}.zip"'},
    )


@app.post("/api/rebuild_db")
def api_rebuild_db() -> Dict[str, Any]:
    rt = get_runtime()
    n = rebuild_db_from_enrolled_dir(rt.db, rt.engine.recognizer)
    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {"rebuilt": n, "message": f"Đã trích xuất và phục hồi CSDL cho {n} sinh viên từ thư mục ảnh."}


# ------------------------------------------------------------------------------
# THU THẬP KHUÔN MẶT TRỰC TIẾP 5 HƯỚNG TRÊN WEB & TẢI ẢNH LÊN
# ------------------------------------------------------------------------------
def _resolve_or_create_student(
    rt: WebKioskRuntime, student_id: str, full_name: str = "", class_name: str = ""
) -> Dict[str, str]:
    sid = _safe_sid(student_id)
    existing = rt.db.get_student(sid)
    if existing is not None:
        name = full_name.strip() or existing["full_name"]
        cname = class_name.strip() or existing.get("class_name") or ""
        if full_name.strip() or class_name.strip():
            rt.db.upsert_student(sid, name, cname)
        return {"student_id": sid, "full_name": name, "class_name": cname}

    if not full_name.strip():
        raise HTTPException(
            status_code=404,
            detail="MSV chưa có trong Danh sách Sinh viên. Vui lòng thêm sinh viên hoặc nhập file Excel trước!",
        )
    rt.db.upsert_student(sid, full_name.strip(), class_name.strip())
    return {"student_id": sid, "full_name": full_name.strip(), "class_name": class_name.strip()}


class StartVideoEnrollPayload(BaseModel):
    student_id: str
    full_name: str = ""
    class_name: str = ""
    duration_sec: float = 5.0


@app.post("/api/enroll/video/start")
def api_start_5s_video_enroll(payload: StartVideoEnrollPayload) -> Dict[str, Any]:
    """
    Bắt đầu thu đoạn video ngắn 5 giây cho sinh viên.
    Đúng hết 5 giây, hệ thống tự động đẩy video vào hàng đợi chạy ngầm để lọc 5 Keyframes chuẩn nhất,
    giúp màn hình thu thập giải phóng ngay cho sinh viên kế tiếp nhập MSV!
    """
    rt = get_runtime()
    st = _resolve_or_create_student(rt, payload.student_id, payload.full_name, payload.class_name)
    state = rt.start_5s_video_recording(
        student_id=st["student_id"],
        full_name=st["full_name"],
        class_name=st["class_name"],
        duration_sec=payload.duration_sec,
    )
    return {
        "message": f"Đang quay video {payload.duration_sec:0.0f} giây cho {st['full_name']} ({st['student_id']})...",
        **state,
    }


@app.post("/api/enroll/video/cancel")
def api_cancel_5s_video_enroll() -> Dict[str, Any]:
    rt = get_runtime()
    state = rt.cancel_5s_video_recording()
    return {"message": "Đã hủy quay video 5 giây.", **state}


@app.get("/api/enroll/video/status")
def api_get_5s_video_enroll_status() -> Dict[str, Any]:
    rt = get_runtime()
    return rt.video_enroll_status_dict()


class StartEnrollSessionPayload(BaseModel):
    student_id: str
    full_name: str = ""
    class_name: str = ""


@app.post("/api/enroll/session/start")
def api_start_enroll_session(payload: StartEnrollSessionPayload) -> Dict[str, Any]:
    rt = get_runtime()
    st = _resolve_or_create_student(rt, payload.student_id, payload.full_name, payload.class_name)
    rt.set_camera_running(True)
    with rt._enroll_lock:
        rt.enroll_sess = LiveEnrollSession(
            active=True,
            done=False,
            student_id=st["student_id"],
            full_name=st["full_name"],
            class_name=st["class_name"],
            last_snap_ts=time.perf_counter() - 1.0,
        )
    return {"message": f"Bắt đầu chụp 5 góc mặt cho {st['full_name']} ({st['student_id']}).", **rt.enroll_status_dict()}


@app.post("/api/enroll/session/snap")
def api_manual_snap_enroll() -> Dict[str, Any]:
    rt = get_runtime()
    with rt._enroll_lock:
        if rt.enroll_sess.active:
            rt.enroll_sess.manual_snap_requested = True
    return rt.enroll_status_dict()


@app.post("/api/enroll/session/reset")
def api_reset_enroll_session() -> Dict[str, Any]:
    rt = get_runtime()
    with rt._enroll_lock:
        s = rt.enroll_sess
        if s.student_id:
            s.active = True
            s.done = False
            s.collected.clear()
            s.thumbs.clear()
            s.thumb_b64.clear()
            s.hold_ready_sec = 0.0
            s.base_yaw = 0.0
            s.base_pitch = 0.495
            s.result_message = ""
    return rt.enroll_status_dict()


@app.post("/api/enroll/session/cancel")
def api_cancel_enroll_session() -> Dict[str, Any]:
    rt = get_runtime()
    with rt._enroll_lock:
        rt.enroll_sess = LiveEnrollSession()
    return {"active": False, "message": "Đã hủy phiên chụp khuôn mặt."}


@app.get("/api/enroll/session/status")
def api_get_enroll_session_status() -> Dict[str, Any]:
    return get_runtime().enroll_status_dict()


@app.post("/api/enroll_webcam")
def api_enroll_webcam(
    student_id: str = Form(...),
    full_name: str = Form(""),
    class_name: str = Form(""),
) -> Dict[str, str]:
    rt = get_runtime()
    st = _resolve_or_create_student(rt, student_id, full_name, class_name)
    rt.set_camera_running(True)
    cam = rt.ensure_camera()
    if cam is None:
        raise HTTPException(status_code=400, detail="Camera đang tạm dừng.")

    samples = []
    tags = ["frontal", "left_15", "right_15", "pitch_up", "pitch_down"]
    deadline = time.perf_counter() + 6.0

    while len(samples) < 5 and time.perf_counter() < deadline:
        ok, raw, _, _ = cam.read()
        if not ok or raw is None:
            continue
        proc = rt.engine.normalizer.apply(raw)
        dets = rt.engine.detector.detect(proc)
        if not dets:
            time.sleep(0.1)
            continue
        best = dets[0]
        aligned = align_face_5pts(proc, best.landmarks)
        tag = tags[len(samples)]
        samples.append((tag, aligned, raw.copy(), best.bbox.tolist()))
        time.sleep(0.32)

    if not samples:
        raise HTTPException(
            status_code=400,
            detail="Không phát hiện thấy khuôn mặt trước Webcam. Hãy ngồi gần ~70 cm và thử lại!",
        )

    cnt = save_enrolled_samples_to_disk_and_db(
        st["student_id"], st["full_name"], st["class_name"], samples, rt.engine.recognizer, rt.db
    )
    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {"message": f"Đã thu thập & lưu {cnt} góc mặt cho {st['full_name']} ({st['student_id']})!"}


@app.post("/api/enroll_upload")
async def api_enroll_upload(
    student_id: str = Form(...),
    full_name: str = Form(""),
    class_name: str = Form(""),
    files: List[UploadFile] = File(...),
) -> Dict[str, str]:
    rt = get_runtime()
    st = _resolve_or_create_student(rt, student_id, full_name, class_name)
    samples = []
    for idx, uf in enumerate(files[:8], start=1):
        content = await uf.read()
        arr = np.frombuffer(content, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        proc = rt.engine.normalizer.apply(bgr)
        dets = rt.engine.detector.detect(proc)
        if not dets:
            continue
        best = dets[0]
        aligned = align_face_5pts(proc, best.landmarks)
        samples.append((f"upload_{idx:02d}", aligned, bgr, best.bbox.tolist()))

    if not samples:
        raise HTTPException(
            status_code=400,
            detail="Không tìm thấy khuôn mặt hợp lệ trong các file ảnh tải lên!",
        )

    cnt = save_enrolled_samples_to_disk_and_db(
        st["student_id"], st["full_name"], st["class_name"], samples, rt.engine.recognizer, rt.db
    )
    rt.renderer.invalidate_avatar_cache()
    rt.engine.reload_database()
    return {"message": f"Đã đăng ký thành công {st['full_name']} ({st['student_id']}) từ {cnt} ảnh!"}


# ------------------------------------------------------------------------------
# QUẢN LÝ NHẬT KÝ ĐIỂM DANH, ĐIỂM DANH THỦ CÔNG & XUẤT BÁO CÁO EXCEL / CSV
# ------------------------------------------------------------------------------
class ManualCheckinPayload(BaseModel):
    student_id: str
    session_date: Optional[str] = None


@app.post("/api/attendance/manual")
def api_manual_checkin(payload: ManualCheckinPayload) -> Dict[str, Any]:
    rt = get_runtime()
    sid = _safe_sid(payload.student_id)
    st = rt.db.get_student(sid)
    if st is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy MSV trong danh sách lớp.")
    rec = rt.db.log_attendance(
        student_id=sid,
        cosine_score=1.0,
        distance_cm=0.0,
        greeting_type="MANUAL",
        snapshot_path="",
        session_date=payload.session_date,
    )
    rt.engine.reload_database()
    return {"message": f"Đã điểm danh thủ công cho {st['full_name']} ({sid}).", "record": _serialize_log(rec)}


@app.delete("/api/attendance/log/{log_id}")
def api_delete_attendance_log(log_id: int) -> Dict[str, object]:
    rt = get_runtime()
    ok = rt.db.delete_attendance_log(log_id)
    rt.engine.reload_database()
    return {"deleted": ok, "message": "Đã xóa bản ghi điểm danh."}


@app.delete("/api/attendance/clear")
def api_clear_session_attendance(session_date: Optional[str] = Query(default=None)) -> Dict[str, object]:
    rt = get_runtime()
    today_str = datetime.now().strftime("%Y-%m-%d")
    target = session_date or today_str
    removed = rt.db.clear_session_logs(session_date=target)
    if target == today_str:
        rt.engine.reset_today_runtime_state()
    rt.engine.reload_database()
    return {"removed": removed, "message": f"Đã xóa {removed} lượt điểm danh ngày {target}."}


@app.get("/api/export_xlsx")
def api_export_xlsx(
    session_date: Optional[str] = Query(default=None),
    class_name: Optional[str] = Query(default=None),
) -> FileResponse:
    rt = get_runtime()
    _, xlsx_path = rt.db.export_session_report(session_date=session_date, class_filter=class_name)
    return FileResponse(
        path=str(xlsx_path),
        filename=xlsx_path.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/export_csv")
def api_export_csv(
    session_date: Optional[str] = Query(default=None),
    class_name: Optional[str] = Query(default=None),
) -> FileResponse:
    rt = get_runtime()
    csv_path, _ = rt.db.export_session_report(session_date=session_date, class_filter=class_name)
    return FileResponse(
        path=str(csv_path),
        filename=csv_path.name,
        media_type="text/csv; charset=utf-8",
    )


def _pick_free_port(preferred: int = 8080) -> int:
    import socket

    for port in range(preferred, preferred + 20):
        busy = False
        for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            try:
                with socket.socket(family, socket.SOCK_STREAM) as s:
                    s.settimeout(0.15)
                    if s.connect_ex((addr, port)) == 0:
                        busy = True
                        break
            except OSError:
                continue
        if not busy:
            return port
    return preferred


if __name__ == "__main__":
    import webbrowser

    port = _pick_free_port(8080)
    url = f"http://127.0.0.1:{port}"
    print(f"\n🌐 Đang khởi động USTH Offline Face Attendance Web tại: {url}\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
