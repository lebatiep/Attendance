"""
Máy Trạng thái Điểm danh Đa đối tượng Bất đồng bộ (Asynchronous Attendance State Machine).
Kết nối toàn bộ 6 bài giảng của TS. Nguyễn Đức Dũng thành một luồng thống nhất:
1. Background Subtraction (MOG2) -> Đánh thức hệ thống.
2. YCbCr-CLAHE -> Chống ngược sáng phòng học.
3. FaceDetector (YuNet / Haar) -> Tìm mặt & 5 điểm mốc.
4. SORT Tracker (Kalman + Hungarian) -> Giữ cố định track_id.
5. Pinhole Distance + GreetingLiveness (YCbCr Skin + Optical Flow) -> Bắt cử chỉ chào & Chống giả mạo.
6. Asynchronous Worker (Top-3 Sharpness Frames -> Affine 112x112 -> SFace CNN -> Brute-Force/FLANN -> Cooldown SQLite).
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from src.config_loader import SNAPSHOTS_DIR, save_config
from src.database import AttendanceDatabase
from src.detector import FaceDetector
from src.geometry_3d import (
    PoseEstimate,
    align_face_5pts,
    calibrate_focal_length_px,
    estimate_distance_pinhole_cm,
    estimate_head_pose_5pts,
)
from src.greeting_liveness import GreetingDebugInfo, GreetingLivenessAnalyzer
from src.preprocessing import IlluminationNormalizer, MotionWakeupGate
from src.quality import FaceSample, TopKFaceBuffer, evaluate_face_quality
from src.recognizer import FaceRecognizerEngine, MatchCandidate
from src.tracker import SORTTracker, TrackedFace


class TrackPhase(str, Enum):
    FAR_IGNORED = "FAR_IGNORED"
    TOO_CLOSE = "TOO_CLOSE"
    WAITING_GREETING = "WAITING_GREETING"
    SPOOF_REJECTED = "SPOOF_REJECTED"
    VERIFYING = "VERIFYING"
    CONFIRMED = "CONFIRMED"
    ALREADY_CHECKED_IN = "ALREADY_CHECKED_IN"
    UNKNOWN_RETRY = "UNKNOWN_RETRY"


@dataclass
class TrackRenderView:
    track_id: int
    bbox: np.ndarray
    landmarks: np.ndarray
    phase: TrackPhase
    distance_cm: float
    greeting_progress: float
    status_label: str
    student_id: Optional[str] = None
    full_name: str = ""
    cosine_score: float = 0.0
    quality_score: float = 0.0
    aligned_preview: Optional[np.ndarray] = None
    debug_greeting: Optional[GreetingDebugInfo] = None


@dataclass
class PipelineFrameOutput:
    raw_frame: np.ndarray
    processed_frame: np.ndarray
    tracks: List[TrackRenderView]
    fps: float
    is_sleeping: bool
    clahe_enabled: bool
    detector_type: str
    greeting_mode: str
    matcher_info: str
    enrolled_students: int
    enrolled_vectors: int
    present_today: int
    latest_checkin: Optional[Dict[str, Any]]
    recent_logs: List[Dict[str, Any]]
    banner_flash_active: bool
    banner_message: str
    banner_is_alert: bool
    fg_mask_small: Optional[np.ndarray] = None


@dataclass
class _TrackSessionState:
    track_id: int
    phase: TrackPhase = TrackPhase.WAITING_GREETING
    buffer: TopKFaceBuffer = field(default_factory=lambda: TopKFaceBuffer(k=3))
    greeting_latched: bool = False
    pending_future: Optional[Future] = None
    student_id: Optional[str] = None
    full_name: str = ""
    class_name: str = ""
    cosine_score: float = 0.0
    checkin_time_short: str = ""
    retries: int = 0
    phase_until_ts: float = 0.0
    last_seen_ts: float = 0.0
    last_aligned: Optional[np.ndarray] = None
    last_quality: float = 0.0


def _play_chime_async(success: bool = True) -> None:
    if os.name != "nt":
        return

    def _beep() -> None:
        try:
            import winsound

            if success:
                winsound.Beep(1046, 90)
                winsound.Beep(1318, 130)
            else:
                winsound.Beep(360, 220)
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


class AttendancePipelineEngine:
    """Bộ điều phối trung tâm dùng chung cho cả Desktop App, Web Kiosk và Kiểm thử Tự động."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        db: Optional[AttendanceDatabase] = None,
    ) -> None:
        self.cfg = cfg
        self.db = db or AttendanceDatabase()

        prep_cfg = cfg["preprocessing"]
        det_cfg = cfg["detection"]
        trk_cfg = cfg["tracking"]
        grt_cfg = cfg["greeting"]
        rec_cfg = cfg["recognition"]

        self.clahe_enabled: bool = bool(prep_cfg.get("enable_clahe", True))
        self.bg_wakeup_enabled: bool = bool(prep_cfg.get("enable_bg_wakeup", True))
        self.debug_overlay: bool = False

        self.normalizer = IlluminationNormalizer(
            clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
            grid_size=int(prep_cfg.get("clahe_grid_size", 8)),
        )
        self.wakeup_gate = MotionWakeupGate(
            motion_ratio_thresh=float(prep_cfg.get("bg_motion_ratio_thresh", 0.008)),
            sleep_after_sec=float(prep_cfg.get("bg_sleep_after_sec", 5.0)),
        )

        self.detector = FaceDetector(
            detector_type=str(det_cfg.get("detector_type", "yunet")),
            score_threshold=float(det_cfg.get("score_threshold", 0.75)),
            nms_threshold=float(det_cfg.get("nms_threshold", 0.35)),
            top_k=int(det_cfg.get("top_k", 50)),
            max_dim=int(det_cfg.get("max_dim", 480)),
            backend_pref=str(det_cfg.get("backend", "auto")),
        )
        self.tracker = SORTTracker(
            max_age_sec=float(trk_cfg.get("max_age_sec", 0.75)),
            min_hits=int(trk_cfg.get("min_hits", 2)),
            iou_threshold=float(trk_cfg.get("iou_threshold", 0.25)),
        )
        self.greeting_analyzer = GreetingLivenessAnalyzer(
            mode=str(grt_cfg.get("default_mode", "HAND_WAVE")),
            window_duration_sec=float(grt_cfg.get("window_duration_sec", 1.35)),
            skin_cb_range=(int(grt_cfg.get("skin_cb_min", 77)), int(grt_cfg.get("skin_cb_max", 127))),
            skin_cr_range=(int(grt_cfg.get("skin_cr_min", 133)), int(grt_cfg.get("skin_cr_max", 173))),
            min_skin_area_ratio=float(grt_cfg.get("min_skin_area_ratio", 0.08)),
            wave_speed_thresh=float(grt_cfg.get("wave_speed_thresh", 1.65)),
            min_direction_flips=int(grt_cfg.get("min_direction_flips", 2)),
            anti_spoof_ratio=float(grt_cfg.get("anti_spoof_ratio", 2.2)),
            max_rigid_face_motion=float(grt_cfg.get("max_rigid_face_motion", 3.2)),
            gaze_hold_sec=float(grt_cfg.get("gaze_hold_sec", 0.55)),
        )
        self.recognizer = FaceRecognizerEngine(
            cosine_threshold=float(rec_cfg.get("cosine_threshold", 0.38)),
            matcher_type=str(rec_cfg.get("matcher_type", "auto")),
            flann_trees=int(rec_cfg.get("flann_trees", 4)),
            flann_checks=int(rec_cfg.get("flann_checks", 32)),
            backend_pref=str(det_cfg.get("backend", "auto")),
        )

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rec_worker")
        self._sessions: Dict[int, _TrackSessionState] = {}
        self._cooldown_map: Dict[str, Tuple[float, str]] = {}  # student_id -> (ts, HH:MM:SS)
        self._state_lock = threading.Lock()

        self._latest_checkin: Optional[Dict[str, Any]] = None
        self._recent_logs: List[Dict[str, Any]] = []
        self._present_today: int = 0
        self._banner_until_ts: float = 0.0
        self._banner_msg: str = ""
        self._banner_is_alert: bool = False
        self._last_largest_face_w: float = 0.0
        self._last_frame_w: int = 1280

        self.reload_database()

    def reload_database(self) -> None:
        records = self.db.load_all_vector_records()
        self.recognizer.rebuild_index(records)
        logs = self.db.get_session_logs(limit=200)
        present = self.db.get_present_student_count()
        cooldown_sec = float(self.cfg["recognition"].get("cooldown_seconds", 300))
        now_wall = time.time()
        rebuilt_cd: Dict[str, Tuple[float, str]] = {}
        for lg in logs:
            sid = str(lg.get("student_id", "")).upper()
            if not sid or sid in rebuilt_cd:
                continue
            ctime_str = str(lg.get("checkin_time", ""))
            try:
                ts_wall = datetime.strptime(ctime_str, "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                continue
            if (now_wall - ts_wall) < cooldown_sec:
                rebuilt_cd[sid] = (ts_wall, ctime_str[-8:])

        with self._state_lock:
            self._recent_logs = logs[:12]
            self._present_today = present
            self._cooldown_map = rebuilt_cd
            self._latest_checkin = logs[0] if logs else None

    def reset_today_runtime_state(self) -> None:
        with self._state_lock:
            self._cooldown_map.clear()
            self._latest_checkin = None
            self._recent_logs.clear()
            self._present_today = 0
            self._banner_until_ts = 0.0
            self._banner_msg = ""
        for sess in self._sessions.values():
            if sess.phase in (TrackPhase.CONFIRMED, TrackPhase.ALREADY_CHECKED_IN):
                sess.phase = TrackPhase.WAITING_GREETING
                sess.greeting_latched = False
                sess.buffer.clear()

    def toggle_clahe(self) -> bool:
        self.clahe_enabled = not self.clahe_enabled
        return self.clahe_enabled

    def toggle_greeting_mode(self) -> str:
        mode = self.greeting_analyzer.toggle_mode()
        for sess in self._sessions.values():
            if sess.phase == TrackPhase.WAITING_GREETING:
                sess.greeting_latched = False
        return mode

    def toggle_debug_overlay(self) -> bool:
        self.debug_overlay = not self.debug_overlay
        return self.debug_overlay

    def toggle_detector_type(self) -> str:
        new_type = "haar" if self.detector.detector_type == "yunet" else "yunet"
        det_cfg = self.cfg["detection"]
        self.detector = FaceDetector(
            detector_type=new_type,
            score_threshold=float(det_cfg.get("score_threshold", 0.75)),
            nms_threshold=float(det_cfg.get("nms_threshold", 0.35)),
            top_k=int(det_cfg.get("top_k", 50)),
            max_dim=int(det_cfg.get("max_dim", 480)),
            backend_pref=str(det_cfg.get("backend", "auto")),
        )
        self.tracker.reset()
        self._sessions.clear()
        return new_type

    def calibrate_focal_at_70cm(self) -> Optional[float]:
        if self._last_largest_face_w <= 20.0:
            return None
        new_fx = calibrate_focal_length_px(
            face_width_px=self._last_largest_face_w,
            frame_width_px=self._last_frame_w,
            known_distance_cm=70.0,
            real_face_width_cm=float(self.cfg["geometry_pinhole"]["avg_face_width_cm"]),
        )
        self.cfg["geometry_pinhole"]["focal_length_px"] = round(new_fx, 2)
        try:
            save_config(self.cfg)
        except Exception:
            pass
        return new_fx

    def _submit_verification(
        self,
        sess: _TrackSessionState,
        snapshot_frame: np.ndarray,
        bbox: np.ndarray,
        distance_cm: float,
        greeting_mode: str,
    ) -> None:
        faces_112 = [s.aligned_bgr.copy() for s in sess.buffer.samples]
        snap_copy = snapshot_frame.copy()
        box_copy = bbox.copy()

        def _worker() -> Tuple[MatchCandidate, Optional[Dict[str, Any]], str]:
            emb = self.recognizer.extract_aggregated_embedding(faces_112)
            cand = self.recognizer.match(emb)
            if not cand.is_matched or cand.student_id is None:
                return cand, None, ""

            sid = cand.student_id
            cooldown_sec = float(self.cfg["recognition"].get("cooldown_seconds", 300))
            now_wall = time.time()

            with self._state_lock:
                prev_entry = self._cooldown_map.get(sid)
                if prev_entry is not None and (now_wall - prev_entry[0]) < cooldown_sec:
                    return cand, None, prev_entry[1]
                time_short = datetime.now().strftime("%H:%M:%S")
                self._cooldown_map[sid] = (now_wall, time_short)

            snap_rel = ""
            if bool(self.cfg["app"].get("save_snapshots", True)):
                SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_file = SNAPSHOTS_DIR / f"{sid}_{ts_file}.jpg"
                x1, y1, x2, y2 = [int(v) for v in box_copy]
                vis = snap_copy.copy()
                cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 210, 80), 2)
                ok_s, buf_s = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok_s:
                    buf_s.tofile(str(snap_file))
                snap_rel = str(snap_file)

            log_record = self.db.log_attendance(
                student_id=sid,
                cosine_score=cand.cosine_score,
                distance_cm=distance_cm,
                greeting_type=greeting_mode,
                snapshot_path=snap_rel,
            )
            # Đính kèm ảnh căn chỉnh trực tiếp để Dashboard hiển thị tức thì
            log_record["live_aligned_bgr"] = faces_112[0]
            return cand, log_record, datetime.now().strftime("%H:%M:%S")

        sess.phase = TrackPhase.VERIFYING
        sess.pending_future = self._executor.submit(_worker)

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        dt: float = 0.033,
        fps: float = 30.0,
    ) -> PipelineFrameOutput:
        now_ts = time.perf_counter()
        h_img, w_img = raw_bgr.shape[:2]
        self._last_frame_w = w_img

        # 1. Background Subtraction Wake-up Gate
        has_active_tracks = len(self.tracker.tracks) > 0
        is_awake, fg_mask = self.wakeup_gate.update(
            raw_bgr, force_awake=(not self.bg_wakeup_enabled) or has_active_tracks
        )

        if not is_awake:
            return self._build_output(raw_bgr, raw_bgr, [], fps, True, fg_mask, now_ts)

        # 2. YCbCr-CLAHE Illumination Normalization
        proc_bgr = self.normalizer.apply(raw_bgr) if self.clahe_enabled else raw_bgr

        # 3. Face Detection + 5 Landmarks
        detections = self.detector.detect(proc_bgr)

        # 4. Time-Adaptive SORT Tracking
        tracked_faces = self.tracker.update(detections, dt=dt)

        pin_cfg = self.cfg["geometry_pinhole"]
        qual_cfg = self.cfg["quality"]
        top_k = int(qual_cfg.get("top_k_frames", 3))
        min_dist = float(pin_cfg.get("min_checkin_dist_cm", 40.0))
        max_dist = float(pin_cfg.get("max_checkin_dist_cm", 145.0))

        render_views: List[TrackRenderView] = []
        largest_w = 0.0

        for tf in tracked_faces:
            fw = float(tf.bbox[2] - tf.bbox[0])
            largest_w = max(largest_w, fw)

            dist_cm = estimate_distance_pinhole_cm(
                face_width_px=fw,
                frame_width_px=w_img,
                base_focal_px=float(pin_cfg.get("focal_length_px", 640.0)),
                real_face_width_cm=float(pin_cfg.get("avg_face_width_cm", 15.0)),
            )

            sess = self._sessions.get(tf.track_id)
            if sess is None:
                sess = _TrackSessionState(
                    track_id=tf.track_id, buffer=TopKFaceBuffer(k=top_k), last_seen_ts=now_ts
                )
                self._sessions[tf.track_id] = sess
            sess.last_seen_ts = now_ts

            pose: PoseEstimate = estimate_head_pose_5pts(
                tf.landmarks, max_yaw_asymmetry=float(qual_cfg.get("max_yaw_asymmetry", 0.34))
            )
            aligned_112 = align_face_5pts(proc_bgr, tf.landmarks)
            is_good, q_score, lap_var = evaluate_face_quality(
                aligned_112,
                pose,
                face_width_px=fw,
                min_laplacian_var=float(qual_cfg.get("min_laplacian_var", 32.0)),
            )
            sess.last_aligned = aligned_112
            sess.last_quality = q_score

            # Kiểm tra kết quả từ luồng Worker bất đồng bộ nếu đang VERIFYING
            if sess.phase == TrackPhase.VERIFYING and sess.pending_future is not None:
                if sess.pending_future.done():
                    try:
                        cand, log_rec, prev_time = sess.pending_future.result()
                        sess.cosine_score = cand.cosine_score
                        if cand.is_matched and cand.student_id is not None:
                            sess.student_id = cand.student_id
                            sess.full_name = cand.full_name
                            sess.class_name = cand.class_name
                            if log_rec is not None:
                                sess.phase = TrackPhase.CONFIRMED
                                sess.checkin_time_short = prev_time
                                with self._state_lock:
                                    self._latest_checkin = log_rec
                                    self._recent_logs.insert(0, log_rec)
                                    self._recent_logs = self._recent_logs[:12]
                                    self._present_today = self.db.get_present_student_count()
                                    self._banner_until_ts = now_ts + 2.8
                                    self._banner_msg = f"XIN CHÀO {cand.full_name.upper()} ({cand.student_id}) — ĐÃ ĐIỂM DANH ✔"
                                    self._banner_is_alert = False
                                if bool(self.cfg["app"].get("sound_enabled", True)):
                                    _play_chime_async(True)
                            else:
                                sess.phase = TrackPhase.ALREADY_CHECKED_IN
                                sess.checkin_time_short = prev_time
                        else:
                            sess.retries += 1
                            sess.phase = TrackPhase.UNKNOWN_RETRY
                            sess.phase_until_ts = now_ts + 1.4
                            sess.buffer.clear()
                            if sess.retries >= 2:
                                sess.greeting_latched = False
                                self.greeting_analyzer.reset_track(tf.track_id)
                    except Exception:
                        sess.phase = TrackPhase.WAITING_GREETING
                        sess.greeting_latched = False
                    finally:
                        sess.pending_future = None

            # Xử lý chuyển pha cho các Track chưa chốt danh tính
            grt_prog = 1.0
            status_lbl = ""
            dbg_greeting: Optional[GreetingDebugInfo] = None

            if sess.phase == TrackPhase.CONFIRMED:
                status_lbl = f"{sess.full_name} ({sess.student_id}) - Điểm danh OK [{sess.checkin_time_short}]"
            elif sess.phase == TrackPhase.ALREADY_CHECKED_IN:
                status_lbl = f"{sess.full_name} - Đã điểm danh lúc {sess.checkin_time_short} ✔"
            elif sess.phase == TrackPhase.VERIFYING:
                status_lbl = "Đang đối sánh CNN + FLANN..."
                grt_prog = 1.0
            elif sess.phase == TrackPhase.SPOOF_REJECTED:
                grt_prog = 0.0
                status_lbl = "CẢNH BÁO GIẢ MẠO: Phát hiện lắc ảnh/màn hình cứng!"
                if now_ts >= sess.phase_until_ts:
                    sess.phase = TrackPhase.WAITING_GREETING
                    self.greeting_analyzer.reset_track(tf.track_id)
            elif sess.phase == TrackPhase.UNKNOWN_RETRY and now_ts < sess.phase_until_ts:
                grt_prog = 0.4
                status_lbl = f"Chưa khớp CSDL (Cosine={sess.cosine_score:.2f}) - Nhìn thẳng thử lại..."
            else:
                # Kiểm tra cổng khoảng cách Pinhole
                if dist_cm > max_dist:
                    sess.phase = TrackPhase.FAR_IGNORED
                    grt_prog = 0.0
                    status_lbl = f"Ở xa ({dist_cm:.0f} cm) - Bước lại gần để chào"
                elif dist_cm < min_dist:
                    sess.phase = TrackPhase.TOO_CLOSE
                    grt_prog = 0.0
                    status_lbl = f"Đứng quá sát ({dist_cm:.0f} cm) - Lùi nhẹ ra ~70 cm"
                else:
                    sess.phase = TrackPhase.WAITING_GREETING
                    if is_good:
                        sess.buffer.add(
                            FaceSample(
                                aligned_bgr=aligned_112,
                                quality_score=q_score,
                                sharpness_var=lap_var,
                                frontal_score=pose.frontal_score,
                                timestamp=now_ts,
                            )
                        )

                    grt_res = self.greeting_analyzer.analyze(
                        track_id=tf.track_id,
                        bgr_frame=proc_bgr,
                        face_bbox=tf.bbox,
                        pose=pose,
                        now_ts=now_ts,
                        dt=dt,
                    )
                    dbg_greeting = grt_res.debug
                    grt_prog = grt_res.progress
                    status_lbl = grt_res.status_text

                    if grt_res.is_spoof:
                        sess.phase = TrackPhase.SPOOF_REJECTED
                        sess.phase_until_ts = now_ts + 2.0
                        sess.greeting_latched = False
                        sess.buffer.clear()
                        with self._state_lock:
                            self._banner_until_ts = now_ts + 2.2
                            self._banner_msg = "PHÁT HIỆN GIẢ MẠO (CHUYỂN ĐỘNG CỨNG TOÀN KHỐI) — TỪ CHỐI ĐIỂM DANH!"
                            self._banner_is_alert = True
                        if bool(self.cfg["app"].get("sound_enabled", True)):
                            _play_chime_async(False)
                    else:
                        if grt_res.is_verified:
                            sess.greeting_latched = True

                        if sess.greeting_latched:
                            grt_prog = 1.0
                            if len(sess.buffer) >= 1:
                                self._submit_verification(
                                    sess=sess,
                                    snapshot_frame=raw_bgr,
                                    bbox=tf.bbox,
                                    distance_cm=dist_cm,
                                    greeting_mode=self.greeting_analyzer.mode,
                                )
                                status_lbl = "Đang xác thực khuôn mặt..."
                            else:
                                status_lbl = "Đã nhận cử chỉ chào! Nhìn thẳng để chụp mặt rõ..."

            render_views.append(
                TrackRenderView(
                    track_id=tf.track_id,
                    bbox=tf.bbox,
                    landmarks=tf.landmarks,
                    phase=sess.phase,
                    distance_cm=dist_cm,
                    greeting_progress=grt_prog,
                    status_label=status_lbl,
                    student_id=sess.student_id,
                    full_name=sess.full_name,
                    cosine_score=sess.cosine_score,
                    quality_score=q_score,
                    aligned_preview=aligned_112,
                    debug_greeting=dbg_greeting,
                )
            )

        self._last_largest_face_w = largest_w
        self._cleanup_sessions(now_ts)
        self.greeting_analyzer.cleanup_stale(now_ts)

        return self._build_output(
            raw_bgr, proc_bgr, render_views, fps, False, fg_mask, now_ts
        )

    def _cleanup_sessions(self, now_ts: float) -> None:
        stale = [
            tid
            for tid, s in self._sessions.items()
            if (now_ts - s.last_seen_ts) > 2.5 and s.pending_future is None
        ]
        for tid in stale:
            self._sessions.pop(tid, None)

    def _build_output(
        self,
        raw_bgr: np.ndarray,
        proc_bgr: np.ndarray,
        tracks: List[TrackRenderView],
        fps: float,
        is_sleeping: bool,
        fg_mask: Optional[np.ndarray],
        now_ts: float,
    ) -> PipelineFrameOutput:
        n_vec = self.recognizer.enrolled_vector_count
        n_stu = self.recognizer.enrolled_student_count
        m_type = self.recognizer.matcher_type
        if m_type == "flann" or (m_type == "auto" and n_vec >= 200):
            matcher_str = f"FLANN KD-Tree ({n_vec} vecs)"
        else:
            matcher_str = f"Brute-Force ({n_vec} vecs)"

        with self._state_lock:
            banner_active = now_ts < self._banner_until_ts
            banner_msg = self._banner_msg if banner_active else ""
            banner_alert = self._banner_is_alert
            latest = self._latest_checkin
            recent = list(self._recent_logs[:8])
            present = self._present_today

        return PipelineFrameOutput(
            raw_frame=raw_bgr,
            processed_frame=proc_bgr,
            tracks=tracks,
            fps=fps,
            is_sleeping=is_sleeping,
            clahe_enabled=self.clahe_enabled,
            detector_type=self.detector.detector_type.upper(),
            greeting_mode=self.greeting_analyzer.mode,
            matcher_info=matcher_str,
            enrolled_students=n_stu,
            enrolled_vectors=n_vec,
            present_today=present,
            latest_checkin=latest,
            recent_logs=recent,
            banner_flash_active=banner_active,
            banner_message=banner_msg,
            banner_is_alert=banner_alert,
            fg_mask_small=fg_mask,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
