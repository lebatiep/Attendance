"""
Quản lý cấu hình tập trung (config.yaml) và đường dẫn chuẩn toàn dự án.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "attendance.db"
ENROLLED_DIR = DATA_DIR / "enrolled_faces"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
EXPORTS_DIR = DATA_DIR / "exports"
TEST_VIDEOS_DIR = DATA_DIR / "test_videos"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DEFAULT_CONFIG: Dict[str, Any] = {
    "app": {
        "title": "CV Attendance Kiosk - Greeting & Liveness Check-in",
        "canvas_width": 1280,
        "canvas_height": 720,
        "video_panel_width": 860,
        "session_name": "Lop Computer Vision - TS. Nguyen Duc Dung",
        "sound_enabled": True,
        "save_snapshots": True,
    },
    "camera": {
        "source": 0,
        "width": 1280,
        "height": 720,
        "target_fps": 30,
        "flip_horizontal": True,
    },
    "preprocessing": {
        "enable_clahe": True,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "enable_bg_wakeup": True,
        "bg_motion_ratio_thresh": 0.008,
        "bg_sleep_after_sec": 5.0,
    },
    "detection": {
        "backend": "auto",
        "detector_type": "yunet",
        "max_dim": 480,
        "score_threshold": 0.75,
        "nms_threshold": 0.35,
        "top_k": 50,
    },
    "geometry_pinhole": {
        "avg_face_width_cm": 15.0,
        "focal_length_px": 640.0,
        "min_checkin_dist_cm": 40.0,
        "max_checkin_dist_cm": 145.0,
    },
    "quality": {
        "min_laplacian_var": 32.0,
        "max_yaw_asymmetry": 0.34,
        "top_k_frames": 3,
    },
    "tracking": {
        "max_age_sec": 0.75,
        "min_hits": 2,
        "iou_threshold": 0.25,
    },
    "greeting": {
        "default_mode": "HAND_WAVE",
        "window_duration_sec": 1.35,
        "skin_cb_min": 77,
        "skin_cb_max": 127,
        "skin_cr_min": 133,
        "skin_cr_max": 173,
        "min_skin_area_ratio": 0.08,
        "wave_speed_thresh": 1.65,
        "min_direction_flips": 2,
        "anti_spoof_ratio": 2.2,
        "max_rigid_face_motion": 3.2,
        "gaze_hold_sec": 0.55,
    },
    "recognition": {
        "cosine_threshold": 0.38,
        "matcher_type": "auto",
        "flann_trees": 4,
        "flann_checks": 32,
        "cooldown_seconds": 300,
    },
    "enrollment": {
        "samples_per_student": 5,
        "auto_capture_interval_sec": 0.65,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def ensure_data_dirs() -> None:
    for folder in (DATA_DIR, ENROLLED_DIR, SNAPSHOTS_DIR, EXPORTS_DIR, TEST_VIDEOS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    ensure_data_dirs()
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return deepcopy(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def save_config(cfg: Dict[str, Any], config_path: Path | str | None = None) -> None:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
