"""
BỘ KIỂM THỬ TỰ ĐỘNG TOÀN DIỆN (PYTEST SUITE)
Kiểm chứng đầy đủ 9 thành phần từ công thức toán học đến luồng Kiosk 1280x720 End-to-End.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.camera import SyntheticGreetingStream
from src.config_loader import load_config
from src.database import AttendanceDatabase
from src.geometry_3d import (
    ARCFACE_REF_5PTS,
    FaceDetection,
    align_face_5pts,
    calibrate_focal_length_px,
    estimate_distance_pinhole_cm,
    estimate_head_pose_5pts,
)
from src.greeting_liveness import GreetingLivenessAnalyzer
from src.hog_features import extract_hog_descriptor
from src.preprocessing import IlluminationNormalizer, MotionWakeupGate, extract_skin_mask_ycbcr
from src.quality import FaceSample, TopKFaceBuffer, compute_sharpness_metrics
from src.recognizer import EnrolledVectorRecord, FaceRecognizerEngine
from src.state_machine import AttendancePipelineEngine
from src.tracker import SORTTracker
from src.ui_renderer import KioskUIRenderer


def test_ycbcr_clahe_and_skin_mask() -> None:
    normalizer = IlluminationNormalizer(clip_limit=2.0, grid_size=8)
    dark_img = np.full((120, 120, 3), 28, dtype=np.uint8)
    cv2.circle(dark_img, (60, 60), 30, (65, 80, 110), -1)
    bright_img = normalizer.apply(dark_img)
    assert bright_img.shape == dark_img.shape
    assert float(np.mean(bright_img)) >= float(np.mean(dark_img))

    skin_patch = np.full((80, 80, 3), (138, 168, 214), dtype=np.uint8)
    mask = extract_skin_mask_ycbcr(skin_patch)
    assert mask.shape == (80, 80)
    assert np.count_nonzero(mask) > 0.7 * mask.size


def test_pinhole_distance_and_calibration() -> None:
    fx = calibrate_focal_length_px(face_width_px=140.0, frame_width_px=860, known_distance_cm=70.0)
    est_70 = estimate_distance_pinhole_cm(140.0, 860, base_focal_px=fx)
    est_140 = estimate_distance_pinhole_cm(70.0, 860, base_focal_px=fx)
    assert abs(est_70 - 70.0) < 0.5
    assert abs(est_140 - 140.0) < 1.0


def test_5pt_pose_and_affine_alignment() -> None:
    pose = estimate_head_pose_5pts(ARCFACE_REF_5PTS)
    assert pose.is_frontal
    assert pose.yaw_direction == "FRONTAL"
    assert abs(pose.roll_deg) < 2.0

    src = np.zeros((240, 240, 3), dtype=np.uint8)
    cv2.circle(src, (100, 100), 45, (180, 200, 220), -1)
    aligned = align_face_5pts(src, ARCFACE_REF_5PTS + 40.0)
    assert aligned.shape == (112, 112, 3)


def test_quality_laplacian_rejects_blur() -> None:
    rng = np.random.default_rng(7)
    sharp = rng.integers(30, 220, size=(112, 112, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (15, 15), 4.0)

    lap_sharp, _ = compute_sharpness_metrics(sharp)
    lap_blur, _ = compute_sharpness_metrics(blurred)
    assert lap_sharp > 5.0 * lap_blur

    buf = TopKFaceBuffer(k=2)
    buf.add(FaceSample(blurred, 0.25, lap_blur, 0.9, 1.0))
    buf.add(FaceSample(sharp, 0.92, lap_sharp, 0.95, 2.0))
    buf.add(FaceSample(sharp, 0.78, lap_sharp, 0.85, 3.0))
    assert len(buf) == 2
    assert buf.best is not None and abs(buf.best.quality_score - 0.92) < 1e-5


def test_time_adaptive_sort_tracker_two_crossing_people() -> None:
    tracker = SORTTracker(max_age_sec=0.8, min_hits=2, iou_threshold=0.25)
    first_ids = []

    # Cho 2 người di chuyển ngược chiều nhau với FPS biến thiên (15 FPS -> 30 FPS)
    for step in range(20):
        dt = 0.066 if step % 2 == 0 else 0.033
        x_a = 100.0 + step * 18.0
        x_b = 600.0 - step * 18.0
        det_a = FaceDetection(
            bbox=np.array([x_a, 180.0, x_a + 110.0, 310.0], dtype=np.float32),
            score=0.95,
            landmarks=ARCFACE_REF_5PTS.copy(),
        )
        det_b = FaceDetection(
            bbox=np.array([x_b, 320.0, x_b + 110.0, 450.0], dtype=np.float32),
            score=0.93,
            landmarks=ARCFACE_REF_5PTS.copy(),
        )
        tracks = tracker.update([det_a, det_b], dt=dt)
        if step == 3:
            first_ids = sorted([t.track_id for t in tracks])
        if step >= 3:
            assert sorted([t.track_id for t in tracks]) == first_ids


def test_greeting_hand_wave_accepts_genuine_and_blocks_rigid_spoof() -> None:
    pose = estimate_head_pose_5pts(ARCFACE_REF_5PTS)
    face_box = np.array([552.0, 219.0, 728.0, 443.0], dtype=np.float32)

    # 1. Người thật vẫy bàn tay bên cạnh khuôn mặt đứng yên
    analyzer_ok = GreetingLivenessAnalyzer(mode="HAND_WAVE")
    stream_ok = SyntheticGreetingStream(width=1280, height=720, fps=200, spoof_mode=False)
    verified = False
    ts = 0.0
    for _ in range(38):
        _, frm = stream_ok.read()
        ts += 0.033
        res = analyzer_ok.analyze(1, frm, face_box, pose, ts, 0.033)
        if res.is_verified and not res.is_spoof:
            verified = True
            break
    assert verified, "Cử chỉ vẫy tay hợp lệ phải được xác nhận!"

    # 2. Kẻ gian cầm điện thoại lắc ảnh (cả mặt và tay chuyển động cứng cùng pha)
    analyzer_sp = GreetingLivenessAnalyzer(mode="HAND_WAVE")
    stream_sp = SyntheticGreetingStream(width=1280, height=720, fps=200, spoof_mode=True)
    spoof_detected = False
    falsely_verified = False
    ts = 0.0
    for _ in range(38):
        _, frm = stream_sp.read()
        ts += 0.033
        res = analyzer_sp.analyze(2, frm, face_box, pose, ts, 0.033)
        if res.is_spoof:
            spoof_detected = True
        if res.is_verified:
            falsely_verified = True
    assert not falsely_verified, "Lắc điện thoại giả mạo tuyệt đối không được xác nhận!"
    assert spoof_detected, "Hệ thống phải bật cờ cảnh báo giả mạo chuyển động cứng!"


def test_hog_and_sface_bruteforce_vs_flann() -> None:
    dummy = np.full((112, 112, 3), 120, dtype=np.uint8)
    cv2.circle(dummy, (56, 56), 30, (80, 140, 200), -1)

    hog_v = extract_hog_descriptor(dummy)
    assert hog_v.ndim == 1 and len(hog_v) == 1764
    assert abs(float(np.linalg.norm(hog_v)) - 1.0) < 1e-4

    rec = FaceRecognizerEngine(cosine_threshold=0.38)
    emb = rec.extract_embedding(dummy)
    assert emb.shape == (128,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-4

    rng = np.random.default_rng(99)
    records = []
    for i in range(260):
        v = rng.standard_normal(128).astype(np.float32)
        v /= np.linalg.norm(v)
        records.append(EnrolledVectorRecord(f"SV{i:04d}", f"Student {i}", "CV", "frontal", v))
    rec.rebuild_index(records)

    q = records[137].embedding.copy()
    m_bf = rec.match(q, force_method="brute_force")
    m_fl = rec.match(q, force_method="flann")
    assert m_bf.is_matched and m_bf.student_id == "SV0137"
    assert m_fl.is_matched and m_fl.student_id == "SV0137"


def test_sqlite_database_and_excel_export(tmp_path: Path) -> None:
    db = AttendanceDatabase(db_path=tmp_path / "test_att.db")
    db.upsert_student("20230001", "Nguyễn Văn An", "CNTT-K68")
    db.upsert_student("20230002", "Trần Thị Bình", "CNTT-K68")

    v1 = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    saved = db.save_student_embeddings("20230001", [("frontal", v1)])
    assert saved == 1

    recs = db.load_all_vector_records()
    assert len(recs) == 1 and recs[0].full_name == "Nguyễn Văn An"

    db.log_attendance("20230001", cosine_score=0.76, distance_cm=74.5, greeting_type="HAND_WAVE")
    assert db.get_present_student_count() == 1

    csv_p, xlsx_p = db.export_session_report(output_dir=tmp_path)
    assert csv_p.exists() and csv_p.stat().st_size > 50
    assert xlsx_p.exists() and xlsx_p.stat().st_size > 1000


def test_end_to_end_pipeline_and_kiosk_hud_1280x720(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["app"]["sound_enabled"] = False
    cfg["app"]["save_snapshots"] = False
    db = AttendanceDatabase(db_path=tmp_path / "e2e.db")

    engine = AttendancePipelineEngine(cfg=cfg, db=db)
    engine.debug_overlay = True
    renderer = KioskUIRenderer(1280, 720, 860)
    stream = SyntheticGreetingStream(width=1280, height=720, fps=200)

    for _ in range(6):
        _, frm = stream.read()
        out = engine.process_frame(frm, dt=0.033, fps=30.0)
        hud = renderer.render(out, debug_overlay=True)
        assert hud.shape == (720, 1280, 3)

    engine.shutdown()


def test_batch_folder_enrollment_and_web_module_import(tmp_path: Path) -> None:
    import web_app
    from enroll_app import import_students_from_folder
    from src.detector import FaceDetector

    assert web_app.app is not None

    # Tạo thư mục ảnh mẫu có tên Tiếng Việt có dấu để kiểm chứng luồng nhập ảnh Zalo/Drive ngày mai
    incoming = tmp_path / "zalo_class_photos"
    stu_folder = incoming / "20238888_Lê Bá Tiệp"
    stu_folder.mkdir(parents=True, exist_ok=True)

    from sklearn.datasets import fetch_olivetti_faces

    oliv = fetch_olivetti_faces(shuffle=False)
    face_g = (oliv.images[0] * 255.0).astype(np.uint8)
    face_bgr = cv2.cvtColor(cv2.resize(face_g, (170, 205)), cv2.COLOR_GRAY2BGR)
    scene = np.full((480, 640, 3), 55, dtype=np.uint8)
    cv2.ellipse(scene, (320, 230), (102, 126), 0, 0, 360, (35, 30, 28), -1)
    scene[130 : 130 + 205, 235 : 235 + 170] = face_bgr

    img_file = stu_folder / "chan_dung_01.jpg"
    ok_enc, buf = cv2.imencode(".jpg", scene)
    assert ok_enc
    buf.tofile(str(img_file))

    cfg = load_config()
    db = AttendanceDatabase(db_path=tmp_path / "import_test.db")
    norm = IlluminationNormalizer()
    det = FaceDetector("yunet", score_threshold=0.50)
    rec = FaceRecognizerEngine()

    # Tạm thời trỏ ENROLLED_DIR sang tmp_path để không ghi rác vào thư mục dự án thật
    import enroll_app

    old_dir = enroll_app.ENROLLED_DIR
    enroll_app.ENROLLED_DIR = tmp_path / "enrolled_out"
    try:
        cnt = import_students_from_folder(incoming, "CV-2026", cfg, db, norm, det, rec)
        assert cnt == 1
        students = db.list_students()
        assert len(students) == 1
        assert students[0]["student_id"] == "20238888"
        assert students[0]["full_name"] == "Lê Bá Tiệp"
    finally:
        enroll_app.ENROLLED_DIR = old_dir

