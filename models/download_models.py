"""
Tự động tải và kiểm tra tính toàn vẹn các mô hình Thị giác máy tính chuẩn từ OpenCV Zoo:
1. YuNet Face Detector (face_detection_yunet_2023mar.onnx) - ~230 KB
2. SFace Face Recognizer (face_recognition_sface_2021dec.onnx) - ~36.9 MB
3. Viola-Jones Haar Cascade (haarcascade_frontalface_default.xml) - Baseline so sánh
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

MODELS_DIR = Path(__file__).resolve().parent

MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "face_detection_yunet.onnx": {
        "min_bytes": 150_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        ],
    },
    "face_recognition_sface.onnx": {
        "min_bytes": 30_000_000,
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        ],
    },
}


def _download_with_fallback(dest: Path, urls: List[str], min_bytes: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".part")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CV-Attendance/1.0"}

    for url in urls:
        try:
            print(f"[Models] Đang tải {dest.name} từ:\n  -> {url}")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)

            size = tmp_path.stat().st_size
            if size < min_bytes:
                print(f"[Models] Cảnh báo: Kích thước file tải về quá nhỏ ({size} bytes < {min_bytes}). Thử nguồn khác...")
                tmp_path.unlink(missing_ok=True)
                continue

            tmp_path.replace(dest)
            print(f"[Models] Hoàn tất tải {dest.name} ({size / (1024 * 1024):.2f} MB).")
            return True
        except Exception as exc:
            print(f"[Models] Lỗi khi tải từ {url}: {exc}")
            tmp_path.unlink(missing_ok=True)

    return False


def _ensure_haar_cascade(models_dir: Path) -> Path:
    dest = models_dir / "haarcascade_frontalface_default.xml"
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest

    try:
        import cv2

        builtin = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if builtin.exists():
            shutil.copy2(builtin, dest)
            print(f"[Models] Đã sao chép {dest.name} từ OpenCV builtin.")
            return dest
    except Exception:
        pass

    _download_with_fallback(
        dest,
        [
            "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml"
        ],
        min_bytes=100_000,
    )
    return dest


def ensure_models(models_dir: Path | None = None, verify_load: bool = True) -> Dict[str, Path]:
    """Đảm bảo toàn bộ model ONNX và Haar XML đã sẵn sàng và đọc được bằng OpenCV."""
    target_dir = models_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved: Dict[str, Path] = {}
    for filename, spec in MODEL_SPECS.items():
        path = target_dir / filename
        min_bytes = int(spec["min_bytes"])
        urls = list(spec["urls"])  # type: ignore[arg-type]

        if not path.exists() or path.stat().st_size < min_bytes:
            ok = _download_with_fallback(path, urls, min_bytes)
            if not ok:
                raise RuntimeError(f"Không thể tải mô hình bắt buộc: {filename}")
        resolved[filename] = path

    resolved["haarcascade_frontalface_default.xml"] = _ensure_haar_cascade(target_dir)

    if verify_load:
        import cv2

        det = cv2.FaceDetectorYN.create(
            str(resolved["face_detection_yunet.onnx"]), "", (320, 320), 0.7, 0.3, 50
        )
        rec = cv2.FaceRecognizerSF.create(
            str(resolved["face_recognition_sface.onnx"]), ""
        )
        haar_ok = True
        if hasattr(cv2, "CascadeClassifier"):
            haar = cv2.CascadeClassifier(str(resolved["haarcascade_frontalface_default.xml"]))
            haar_ok = not haar.empty()
        if det is None or rec is None or not haar_ok:
            raise RuntimeError("Một trong các mô hình bị lỗi khi nạp vào OpenCV DNN.")
        print(
            f"[Models] Kiểm tra nạp OpenCV {cv2.__version__} "
            f"(YuNet + SFace + Haar={'OK' if hasattr(cv2, 'CascadeClassifier') else 'XML Ready'}): OK!"
        )

    return resolved


if __name__ == "__main__":
    try:
        paths = ensure_models(verify_load=True)
        for name, p in paths.items():
            print(f"  ✔ {name}: {p} ({p.stat().st_size:,} bytes)")
    except Exception as err:
        print(f"[Models] THẤT BẠI: {err}", file=sys.stderr)
        sys.exit(1)
