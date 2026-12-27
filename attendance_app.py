"""
ỨNG DỤNG KIOSK ĐIỂM DANH CHÍNH: "BƯỚC TỚI & CHÀO CAMERA" (DESKTOP 1280x720 HUD)
Tối ưu hóa toàn diện cho Laptop MSI Gaming GF63 Thin & Máy chiếu HDMI lớp học.

Phím tắt điều khiển trực tiếp khi thuyết trình trước TS. Nguyễn Đức Dũng:
  [M] : Chuyển đổi nóng chế độ Chào ("VẪY TAY CHÀO" <-> "NHÌN THẲNG NHANH")
  [D] : Bật/Tắt lớp phủ DEBUG CV (hiện trực tiếp YCbCr Skin Mask + Vector Optical Flow + 5 Landmarks + Mặt 112x112)
  [C] : Bật/Tắt cân bằng sáng YCbCr-CLAHE (Demo trực tiếp khả năng chống ngược sáng phòng học)
  [H] : Đổi nóng bộ phát hiện mặt YuNet (CNN) <-> Viola-Jones (Haar Cascade)
  [K] : Hiệu chuẩn nhanh tiêu cự Pinhole ở khoảng cách đứng chuẩn 70 cm
  [R] : Tải nóng lại CSDL sinh viên vừa đăng ký mới
  [E] : Xuất ngay báo cáo điểm danh ra file CSV & Excel (.xlsx) tô màu Có mặt / Vắng mặt
  [Q] / [ESC] : Thoát ứng dụng an toàn
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2

from src.camera import ThreadedCamera
from src.config_loader import load_config
from src.database import AttendanceDatabase
from src.state_machine import AttendancePipelineEngine
from src.ui_renderer import KioskUIRenderer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ứng dụng Điểm danh Tương tác 'Bước tới & Chào Camera' (CV Kiosk 1280x720)"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Nguồn hình: 0 (Webcam MSI GF63), đường dẫn video .mp4, rtsp://, hoặc 'synthetic'",
    )
    parser.add_argument(
        "--mode",
        choices=["HAND_WAVE", "DIRECT_GAZE"],
        default=None,
        help="Chế độ chào mặc định khi khởi động",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ghi đè ngưỡng quyết định Cosine Similarity θ",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Bật sẵn chế độ hiển thị lớp phủ Debug CV ngay khi mở app",
    )
    parser.add_argument(
        "--record-out",
        default=None,
        help="Ghi lại toàn bộ màn hình Kiosk 1280x720 ra file video .mp4 làm tư liệu báo cáo",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Giới hạn số frame chạy (dùng cho kiểm thử tự động CI/Benchmark, 0 = chạy vô hạn)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy không mở cửa sổ cv2.imshow (dùng khi test hiệu năng hoặc ghi video nền)",
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.mode:
        cfg["greeting"]["default_mode"] = args.mode
    if args.threshold is not None:
        cfg["recognition"]["cosine_threshold"] = args.threshold

    cam_src = args.source if args.source is not None else cfg["camera"]["source"]

    db = AttendanceDatabase()
    engine = AttendancePipelineEngine(cfg=cfg, db=db)
    if args.debug:
        engine.debug_overlay = True

    renderer = KioskUIRenderer(
        canvas_width=int(cfg["app"]["canvas_width"]),
        canvas_height=int(cfg["app"]["canvas_height"]),
        video_panel_width=int(cfg["app"]["video_panel_width"]),
    )

    cam = ThreadedCamera(
        source=cam_src,
        width=int(cfg["camera"]["width"]),
        height=int(cfg["camera"]["height"]),
        target_fps=int(cfg["camera"]["target_fps"]),
        flip_horizontal=bool(cfg["camera"]["flip_horizontal"]),
    ).start()

    writer: Optional[cv2.VideoWriter] = None
    if args.record_out:
        out_path = Path(args.record_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            25.0,
            (renderer.canvas_w, renderer.canvas_h),
        )
        print(f"[Recorder] Đang ghi lại video màn hình Kiosk tại: {out_path}")

    win_name = str(cfg["app"]["title"])
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, renderer.canvas_w, renderer.canvas_h)

    print("\n======================================================================")
    print("  KIOSK ĐIỂM DANH THỊ GIÁC MÁY TÍNH ĐÃ SẴN SÀNG!")
    print(f"  - Sinh viên đã đăng ký : {engine.recognizer.enrolled_student_count} SV ({engine.recognizer.enrolled_vector_count} vectors)")
    print(f"  - Chế độ chào hiện tại : {engine.greeting_analyzer.mode}")
    print("  - Phím tắt: [M] Chế độ | [D] Debug CV | [C] CLAHE | [H] YuNet/Haar | [E] Xuất Excel | [Q] Thoát")
    print("======================================================================\n")

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr, dt, fps = cam.read()
            if not ok or frame_bgr is None:
                break

            out = engine.process_frame(frame_bgr, dt=dt, fps=fps)
            hud_img = renderer.render(out, debug_overlay=engine.debug_overlay)

            if writer is not None:
                writer.write(hud_img)

            if not args.headless:
                cv2.imshow(win_name, hud_img)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord("m"), ord("M")):
                    new_m = engine.toggle_greeting_mode()
                    print(f"[Mode] Đã chuyển chế độ chào sang: {new_m}")
                elif key in (ord("d"), ord("D")):
                    dbg = engine.toggle_debug_overlay()
                    print(f"[Debug CV] Hiển thị lớp phủ kỹ thuật: {'BẬT' if dbg else 'TẮT'}")
                elif key in (ord("c"), ord("C")):
                    cl = engine.toggle_clahe()
                    print(f"[YCbCr-CLAHE] Cân bằng sáng chống ngược sáng: {'BẬT' if cl else 'TẮT'}")
                elif key in (ord("h"), ord("H")):
                    det_t = engine.toggle_detector_type()
                    print(f"[Detector] Đã chuyển bộ phát hiện khuôn mặt sang: {det_t.upper()}")
                elif key in (ord("k"), ord("K")):
                    fx = engine.calibrate_focal_at_70cm()
                    if fx is not None:
                        print(f"[Pinhole] Đã hiệu chuẩn tiêu cự f_x = {fx:.1f} px ở cự ly chuẩn 70 cm!")
                    else:
                        print("[Pinhole] Chưa thấy khuôn mặt đủ rõ để hiệu chuẩn.")
                elif key in (ord("r"), ord("R")):
                    engine.reload_database()
                    print(
                        f"[Database] Đã nạp nóng CSDL: {engine.recognizer.enrolled_student_count} SV."
                    )
                elif key in (ord("e"), ord("E")):
                    csv_p, xlsx_p = db.export_session_report()
                    print(f"[Export] ✔ Đã xuất báo cáo điểm danh:\n  - CSV : {csv_p}\n  - XLSX: {xlsx_p}")

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[App] Đang đóng ứng dụng...")
    finally:
        if writer is not None:
            writer.release()
        cam.stop()
        engine.shutdown()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
