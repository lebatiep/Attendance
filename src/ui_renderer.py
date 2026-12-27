"""
Bộ kết xuất Giao diện Kiosk HUD & Dashboard Chuẩn Máy chiếu 1280x720 (Hỗ trợ đầy đủ Tiếng Việt Unicode).
Thiết kế chuyên biệt cho Laptop MSI Gaming GF63 xuất cổng HDMI lên máy chiếu lớp học:
- Khung Trái (860x720): Luồng Camera + Khung ngắm góc + Thanh tiến trình Vẫy tay + Banner chớp xanh lớn
  + Chế độ [D] Debug CV trực quan hóa YCbCr Skin Mask, Optical Flow Vectors, 5 Landmarks & Aligned 112x112.
- Khung Phải (420x720): Bảng thống kê Sĩ số, Thẻ Sinh viên vừa điểm danh (Đối chiếu ảnh gốc & thực tế)
  và Nhật ký điểm danh thời gian thực.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.state_machine import PipelineFrameOutput, TrackPhase, TrackRenderView


@lru_cache(maxsize=32)
def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _bgr_to_rgb_color(bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (bgr[2], bgr[1], bgr[0])


def _phase_color_bgr(phase: TrackPhase) -> Tuple[int, int, int]:
    if phase in (TrackPhase.CONFIRMED, TrackPhase.ALREADY_CHECKED_IN):
        return (80, 215, 95)       # Xanh lá xác nhận
    if phase == TrackPhase.SPOOF_REJECTED:
        return (55, 55, 240)       # Đỏ cảnh báo giả mạo
    if phase == TrackPhase.VERIFYING:
        return (245, 195, 45)      # Xanh ngọc đang xác thực
    if phase == TrackPhase.UNKNOWN_RETRY:
        return (40, 175, 245)      # Cam thử lại
    if phase in (TrackPhase.FAR_IGNORED, TrackPhase.TOO_CLOSE):
        return (145, 145, 145)     # Xám ngoài vùng chào
    return (240, 190, 50)          # Vàng/Xanh dương đang chờ chào


def _draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    clen = max(12, min(28, int(0.2 * min(x2 - x1, y2 - y1))))
    for px, py, sx, sy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(img, (px, py), (px + sx * clen, py), color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * clen), color, thickness + 1, cv2.LINE_AA)


def _draw_optical_flow_debug(
    video_panel: np.ndarray,
    tr: TrackRenderView,
    scale_x: float,
    scale_y: float,
) -> None:
    dbg = tr.debug_greeting
    if dbg is None:
        return

    rx1, ry1, rx2, ry2 = dbg.roi_rect
    drx1, dry1 = int(rx1 * scale_x), int(ry1 * scale_y)
    drx2, dry2 = int(rx2 * scale_x), int(ry2 * scale_y)
    cv2.rectangle(video_panel, (drx1, dry1), (drx2, dry2), (180, 110, 255), 1, cv2.LINE_AA)

    if dbg.flow_small is not None and dbg.skin_mask_small is not None:
        sh, sw = dbg.skin_mask_small.shape[:2]
        step = 14
        for yy in range(step // 2, sh, step):
            for xx in range(step // 2, sw, step):
                if dbg.skin_mask_small[yy, xx] == 0:
                    continue
                fx, fy = dbg.flow_small[yy, xx]
                if abs(fx) + abs(fy) < 0.8:
                    continue
                px = int(drx1 + (xx / float(sw)) * (drx2 - drx1))
                py = int(dry1 + (yy / float(sh)) * (dry2 - dry1))
                qx = int(px + fx * 3.5)
                qy = int(py + fy * 3.5)
                cv2.arrowedLine(
                    video_panel, (px, py), (qx, qy), (60, 255, 120), 2, tipLength=0.35
                )

    # Hiển thị ô nhỏ YCbCr Skin Mask + Ảnh Mặt đã xoay thẳng 112x112 ở góc dưới bên trái
    ph = video_panel.shape[0]
    inset_y = ph - 165
    if dbg.skin_mask_small is not None:
        skin_vis = cv2.cvtColor(dbg.skin_mask_small, cv2.COLOR_GRAY2BGR)
        skin_vis[:, :, 0] = 0  # Tô ánh vàng-xanh dễ nhìn
        skin_vis = cv2.resize(skin_vis, (150, 105), interpolation=cv2.INTER_NEAREST)
        video_panel[inset_y : inset_y + 105, 16 : 16 + 150] = skin_vis
        cv2.rectangle(video_panel, (16, inset_y), (166, inset_y + 105), (180, 110, 255), 2)

    if tr.aligned_preview is not None:
        al_vis = cv2.resize(tr.aligned_preview, (105, 105), interpolation=cv2.INTER_LINEAR)
        video_panel[inset_y : inset_y + 105, 178 : 178 + 105] = al_vis
        cv2.rectangle(video_panel, (178, inset_y), (283, inset_y + 105), (80, 220, 255), 2)


class KioskUIRenderer:
    """Kết xuất khung hình Kiosk tổng hợp chuẩn 1280x720."""

    def __init__(
        self,
        canvas_width: int = 1280,
        canvas_height: int = 720,
        video_panel_width: int = 860,
    ) -> None:
        self.canvas_w = canvas_width
        self.canvas_h = canvas_height
        self.video_w = video_panel_width
        self.dash_w = canvas_width - video_panel_width
        self._avatar_cache: Dict[str, np.ndarray] = {}

    def _load_avatar(self, path_str: str) -> Optional[np.ndarray]:
        if not path_str:
            return None
        if path_str in self._avatar_cache:
            return self._avatar_cache[path_str]
        p = Path(path_str)
        if not p.exists():
            return None
        img = cv2.imread(str(p))
        if img is None:
            return None
        resized = cv2.resize(img, (86, 86), interpolation=cv2.INTER_AREA)
        self._avatar_cache[path_str] = resized
        return resized

    def render(self, out: PipelineFrameOutput, debug_overlay: bool = False) -> np.ndarray:
        canvas = np.full((self.canvas_h, self.canvas_w, 3), (28, 25, 22), dtype=np.uint8)

        # 1. Dựng Khung Video bên trái (860 x 720)
        src_img = out.processed_frame
        sh, sw = src_img.shape[:2]
        # Co giãn giữ đúng tỉ lệ khung hình (Center-crop phủ kín 860x720)
        scale = max(self.video_w / float(sw), self.canvas_h / float(sh))
        rw, rh = int(sw * scale), int(sh * scale)
        resized = cv2.resize(src_img, (rw, rh), interpolation=cv2.INTER_LINEAR)
        ox = max(0, (rw - self.video_w) // 2)
        oy = max(0, (rh - self.canvas_h) // 2)
        video_panel = resized[oy : oy + self.canvas_h, ox : ox + self.video_w].copy()

        # Thanh nền mờ trên & dưới của Video Panel
        overlay = video_panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.video_w, 46), (18, 18, 18), -1)
        cv2.rectangle(overlay, (0, self.canvas_h - 38), (self.video_w, self.canvas_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.72, video_panel, 0.28, 0, video_panel)

        text_items: List[Tuple[int, int, str, int, bool, Tuple[int, int, int]]] = []

        # Vẽ từng khuôn mặt đang theo vết
        for idx, tr in enumerate(out.tracks):
            bx1 = int(tr.bbox[0] * scale - ox)
            by1 = int(tr.bbox[1] * scale - oy)
            bx2 = int(tr.bbox[2] * scale - ox)
            by2 = int(tr.bbox[3] * scale - oy)
            bx1 = max(2, min(self.video_w - 10, bx1))
            by1 = max(48, min(self.canvas_h - 50, by1))
            bx2 = max(bx1 + 10, min(self.video_w - 2, bx2))
            by2 = max(by1 + 10, min(self.canvas_h - 42, by2))

            col = _phase_color_bgr(tr.phase)
            _draw_corner_box(video_panel, bx1, by1, bx2, by2, col, thickness=2)

            # Vẽ 5 điểm Facial Landmarks khi bật Debug hoặc đang căn chỉnh
            if debug_overlay or tr.phase == TrackPhase.WAITING_GREETING:
                for pt in tr.landmarks:
                    lx = int(pt[0] * scale - ox)
                    ly = int(pt[1] * scale - oy)
                    if 0 <= lx < self.video_w and 0 <= ly < self.canvas_h:
                        cv2.circle(video_panel, (lx, ly), 3, (80, 245, 255), -1, cv2.LINE_AA)

            # Thanh tiến trình Cử chỉ Chào ngay dưới khung mặt
            bar_w = max(110, bx2 - bx1)
            bar_y = min(self.canvas_h - 48, by2 + 8)
            cv2.rectangle(video_panel, (bx1, bar_y), (bx1 + bar_w, bar_y + 8), (50, 50, 50), -1)
            fill_w = int(bar_w * max(0.0, min(1.0, tr.greeting_progress)))
            if fill_w > 0:
                cv2.rectangle(video_panel, (bx1, bar_y), (bx1 + fill_w, bar_y + 8), col, -1)

            # Nhãn ID + Khoảng cách Pinhole phía trên hộp mặt
            top_tag = f"ID#{tr.track_id} | {tr.distance_cm:.0f} cm"
            if debug_overlay:
                top_tag += f" | Q={tr.quality_score:.2f}"
            cv2.rectangle(
                video_panel,
                (bx1, max(48, by1 - 26)),
                (min(self.video_w - 4, bx1 + 215), max(48, by1 - 2)),
                (22, 22, 22),
                -1,
            )
            text_items.append((bx1 + 6, max(49, by1 - 25), top_tag, 14, True, col))
            text_items.append((bx1, min(self.canvas_h - 62, bar_y + 11), tr.status_label, 14, True, (245, 245, 245)))

            if debug_overlay and idx == 0:
                # Quy đổi tỉ lệ từ tọa độ ảnh gốc sang video_panel
                _draw_optical_flow_debug(video_panel, tr, scale, scale)
                if tr.debug_greeting is not None:
                    dbg = tr.debug_greeting
                    text_items.append(
                        (
                            16,
                            self.canvas_h - 186,
                            f"[DEBUG CV] YCbCr Skin={dbg.skin_ratio:.2f} | Flow u_hand={dbg.u_hand:+.2f} | u_face={dbg.u_face:+.2f} | Flips={dbg.direction_flips}",
                            13,
                            True,
                            (180, 235, 255),
                        )
                    )

        # Nếu hệ thống đang ở chế độ SLEEP (Background Subtraction tiết kiệm CPU)
        if out.is_sleeping:
            sleep_ov = video_panel.copy()
            cv2.rectangle(sleep_ov, (180, 290), (self.video_w - 180, 410), (20, 20, 20), -1)
            cv2.addWeighted(sleep_ov, 0.78, video_panel, 0.22, 0, video_panel)
            text_items.append(
                (225, 320, "CHẾ ĐỘ NGHỈ TIẾT KIỆM ĐIỆN (MOG2 Background Gate)", 17, True, (120, 215, 255))
            )
            text_items.append(
                (255, 355, "Bước vào trước camera để tự động đánh thức tức thì", 15, False, (215, 215, 215))
            )

        # Banner Chớp Sáng Lớn khi Điểm danh thành công hoặc Cảnh báo Giả mạo (hóa giải loa nhỏ MSI GF63)
        if out.banner_flash_active and out.banner_message:
            b_col = (40, 45, 215) if out.banner_is_alert else (45, 165, 65)
            border_col = (60, 75, 255) if out.banner_is_alert else (85, 240, 115)
            cv2.rectangle(video_panel, (0, 0), (self.video_w - 1, self.canvas_h - 1), border_col, 7)
            cv2.rectangle(video_panel, (24, 56), (self.video_w - 24, 112), b_col, -1)
            cv2.rectangle(video_panel, (24, 56), (self.video_w - 24, 112), (255, 255, 255), 2)
            text_items.append((40, 71, out.banner_message, 18, True, (255, 255, 255)))

        canvas[:, : self.video_w] = video_panel

        # 2. Dựng Khung Dashboard bên phải (420 x 720)
        dx = self.video_w
        cv2.line(canvas, (dx, 0), (dx, self.canvas_h), (75, 70, 65), 2)

        # Khối Thống kê Sĩ số trên cùng
        cv2.rectangle(canvas, (dx + 14, 14), (self.canvas_w - 14, 128), (42, 38, 34), -1)
        cv2.rectangle(canvas, (dx + 14, 14), (self.canvas_w - 14, 128), (78, 72, 64), 1)

        # Khối Thẻ Sinh viên vừa điểm danh (Featured Card)
        cv2.rectangle(canvas, (dx + 14, 140), (self.canvas_w - 14, 326), (40, 44, 38), -1)
        cv2.rectangle(canvas, (dx + 14, 140), (self.canvas_w - 14, 326), (80, 145, 90), 1)

        # Khối Nhật ký Điểm danh gần nhất
        cv2.rectangle(canvas, (dx + 14, 338), (self.canvas_w - 14, self.canvas_h - 14), (36, 33, 30), -1)
        cv2.rectangle(canvas, (dx + 14, 338), (self.canvas_w - 14, self.canvas_h - 14), (68, 63, 58), 1)

        # Chèn ảnh đối chiếu trên Featured Card nếu có lượt điểm danh
        if out.latest_checkin is not None:
            lc = out.latest_checkin
            av_img = self._load_avatar(str(lc.get("avatar_path", "")))
            if av_img is not None:
                canvas[182 : 182 + 86, dx + 26 : dx + 26 + 86] = av_img
                cv2.rectangle(canvas, (dx + 26, 182), (dx + 112, 268), (160, 160, 160), 1)

            live_al = lc.get("live_aligned_bgr")
            if isinstance(live_al, np.ndarray) and live_al.size > 0:
                live_86 = cv2.resize(live_al, (86, 86), interpolation=cv2.INTER_AREA)
                canvas[182 : 182 + 86, dx + 120 : dx + 120 + 86] = live_86
                cv2.rectangle(canvas, (dx + 120, 182), (dx + 206, 268), (85, 225, 105), 2)

        # 3. Vẽ toàn bộ chữ Tiếng Việt sắc nét một lần duy nhất qua Pillow
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # Thanh thông tin kỹ thuật phía trên Video
        mode_vi = "VẪY TAY CHÀO" if out.greeting_mode == "HAND_WAVE" else "NHÌN THẲNG NHANH"
        clahe_vi = "BẬT" if out.clahe_enabled else "TẮT"
        top_bar = (
            f"FPS: {out.fps:4.1f}  |  Detector: {out.detector_type}  |  "
            f"YCbCr-CLAHE: {clahe_vi}  |  Chế độ: {mode_vi}  |  {out.matcher_info}"
        )
        draw.text((14, 12), top_bar, font=_get_font(14, True), fill=(235, 240, 245))

        # Thanh phím tắt phía dưới Video
        bottom_bar = (
            "[M] Đổi chế độ chào   [D] Debug CV   [C] Bật/Tắt CLAHE   "
            "[H] YuNet/Haar   [K] Hiệu chuẩn 70cm   [E] Xuất Excel   [Q] Thoát"
        )
        draw.text((12, self.canvas_h - 28), bottom_bar, font=_get_font(13, False), fill=(205, 215, 225))

        # Các nhãn gắn theo Track trên Video
        for tx, ty, txt, fsize, fbold, col_bgr in text_items:
            draw.text((tx, ty), txt, font=_get_font(fsize, fbold), fill=_bgr_to_rgb_color(col_bgr))

        # Nội dung Dashboard bên phải
        draw.text(
            (dx + 26, 22),
            "KIOSK ĐIỂM DANH THỊ GIÁC MÁY TÍNH",
            font=_get_font(16, True),
            fill=(110, 210, 255),
        )
        draw.text(
            (dx + 26, 50),
            f"Có mặt hôm nay:  {out.present_today} / {out.enrolled_students} sinh viên",
            font=_get_font(18, True),
            fill=(110, 240, 130),
        )
        draw.text(
            (dx + 26, 84),
            f"CSDL Đặc trưng: {out.enrolled_vectors} vectors (128-D SFace)  |  Cự ly chào: 40–145 cm",
            font=_get_font(12, False),
            fill=(190, 195, 200),
        )

        # Thẻ Sinh viên vừa điểm danh
        draw.text(
            (dx + 26, 148),
            "XÁC NHẬN GẦN NHẤT",
            font=_get_font(14, True),
            fill=(130, 235, 145),
        )
        if out.latest_checkin is not None:
            lc = out.latest_checkin
            has_live_thumb = isinstance(lc.get("live_aligned_bgr"), np.ndarray)
            info_x = dx + (216 if has_live_thumb else 124)
            draw.text(
                (info_x, 180),
                str(lc.get("full_name", "")),
                font=_get_font(16, True),
                fill=(255, 255, 255),
            )
            draw.text(
                (info_x, 206),
                f"MSSV: {lc.get('student_id', '')}",
                font=_get_font(14, True),
                fill=(180, 225, 255),
            )
            if lc.get("class_name"):
                draw.text(
                    (info_x, 228),
                    f"Lớp: {lc.get('class_name')}",
                    font=_get_font(13, False),
                    fill=(210, 210, 210),
                )
            draw.text(
                (info_x, 250),
                f"Cosine: {float(lc.get('cosine_score', 0.0)):.3f}  |  {float(lc.get('distance_cm', 0.0)):.0f} cm",
                font=_get_font(13, True),
                fill=(120, 240, 140),
            )
            ctime_full = str(lc.get("checkin_time", ""))
            draw.text(
                (dx + 26, 286),
                f"Thời gian: {ctime_full}   ({lc.get('greeting_type', '')})",
                font=_get_font(13, False),
                fill=(200, 210, 200),
            )
        else:
            draw.text(
                (dx + 26, 210),
                "Chưa có lượt điểm danh nào trong buổi này.\nHãy bước tới ~75 cm và vẫy tay chào camera!",
                font=_get_font(14, False),
                fill=(175, 180, 185),
            )

        # Bảng Nhật ký gần nhất
        draw.text(
            (dx + 26, 348),
            "NHẬT KÝ ĐIỂM DANH TRONG BUỔI",
            font=_get_font(14, True),
            fill=(230, 210, 140),
        )
        y_row = 382
        if not out.recent_logs:
            draw.text(
                (dx + 26, y_row),
                "(Danh sách trống)",
                font=_get_font(13, False),
                fill=(145, 145, 145),
            )
        else:
            for idx, item in enumerate(out.recent_logs[:8], start=1):
                t_part = str(item.get("checkin_time", ""))[-8:]
                name_short = str(item.get("full_name", ""))[:20]
                sid = str(item.get("student_id", ""))
                sc = float(item.get("cosine_score", 0.0))
                line = f"{idx}. [{t_part}] {name_short} ({sid})  -  {sc:.2f}"
                draw.text(
                    (dx + 26, y_row),
                    line,
                    font=_get_font(13, idx == 1),
                    fill=(245, 250, 245) if idx == 1 else (195, 200, 205),
                )
                y_row += 38

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
