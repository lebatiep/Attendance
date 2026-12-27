"""
CỔNG WEB KIOSK & QUẢN LÝ THU THẬP DỮ LIỆU LỚP HỌC (FASTAPI DASHBOARD - http://localhost:8000)
Dùng chung 100% lõi Computer Vision (AttendancePipelineEngine) với bản Desktop, bổ sung:
- Luồng hình ảnh trực tiếp MJPEG 1280x720 ngay trên trình duyệt (chuyển đổi nóng CLAHE, Debug CV, Mode).
- Biểu mẫu Tiếng Việt thu thập dữ liệu các bạn trong lớp cực nhanh:
  + Nhập danh sách lớp từ Excel một lần, sau đó mỗi bạn chỉ cần điền MSV.
  + Cách 1: Nhập MSV -> Bấm "Chụp 5 góc mặt trực tiếp từ Webcam".
  + Cách 2: Tải lên 1–5 ảnh chân dung bạn bè gửi qua Zalo ngay trên trình duyệt.
- Tải xuống trực tiếp file Báo cáo Điểm danh Excel (.xlsx) & CSV.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from enroll_app import save_enrolled_samples_to_disk_and_db
from src.camera import ThreadedCamera
from src.config_loader import load_config
from src.database import AttendanceDatabase
from src.geometry_3d import align_face_5pts
from src.roster import import_roster
from src.state_machine import AttendancePipelineEngine
from src.ui_renderer import KioskUIRenderer

app = FastAPI(title="CV Attendance Kiosk & Classmate Collection Portal")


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
        self._cam_lock = threading.Lock()
        self._latest_raw: Optional[np.ndarray] = None

    def ensure_camera(self) -> ThreadedCamera:
        with self._cam_lock:
            if self.cam is None:
                src = self.cfg["camera"]["source"]
                try:
                    self.cam = ThreadedCamera(
                        source=src,
                        width=int(self.cfg["camera"]["width"]),
                        height=int(self.cfg["camera"]["height"]),
                        target_fps=int(self.cfg["camera"]["target_fps"]),
                        flip_horizontal=bool(self.cfg["camera"]["flip_horizontal"]),
                    ).start()
                except Exception:
                    self.cam = ThreadedCamera(source="synthetic", width=1280, height=720).start()
            return self.cam


runtime: Optional[WebKioskRuntime] = None


def get_runtime() -> WebKioskRuntime:
    global runtime
    if runtime is None:
        runtime = WebKioskRuntime()
    return runtime


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>CV Attendance Kiosk & Thu thập dữ liệu lớp học</title>
  <style>
    :root { --bg: #11161d; --card: #1b222c; --accent: #38bdf8; --ok: #22c55e; --text: #f1f5f9; }
    * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 16px 22px; }
    h1 { margin: 0 0 6px 0; font-size: 22px; color: var(--accent); }
    .sub { color: #94a3b8; font-size: 13px; margin-bottom: 14px; }
    .grid { display: grid; grid-template-columns: 2.1fr 1fr; gap: 18px; align-items: start; }
    .card { background: var(--card); border: 1px solid #2d3748; border-radius: 10px; padding: 14px; margin-bottom: 16px; }
    .stream-box img { width: 100%; border-radius: 8px; border: 2px solid #334155; display: block; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    button, .btn {
      background: #2563eb; color: #fff; border: none; padding: 8px 13px; border-radius: 6px;
      cursor: pointer; font-weight: 600; font-size: 13px; text-decoration: none; display: inline-block;
    }
    button:hover, .btn:hover { filter: brightness(1.12); }
    .btn-green { background: #16a34a; }
    .btn-amber { background: #d97706; }
    .btn-red { background: #dc2626; padding: 4px 9px; font-size: 12px; }
    input[type="text"], input[type="file"] {
      width: 100%; padding: 8px 10px; margin: 5px 0 10px 0; border-radius: 6px;
      border: 1px solid #475569; background: #0f172a; color: #fff;
    }
    label { font-size: 13px; color: #cbd5e1; font-weight: 600; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #2d3748; text-align: left; }
    th { color: #93c5fd; }
    .badge-ok { color: #4ade80; font-weight: 700; }
    .badge-miss { color: #f87171; }
    #msg { margin-top: 8px; font-size: 13px; font-weight: 600; color: #4ade80; }
  </style>
</head>
<body>
  <h1>🎓 HỆ THỐNG ĐIỂM DANH "BƯỚC TỚI & CHÀO CAMERA" + THU THẬP DỮ LIỆU LỚP</h1>
  <div class="sub">Môn Thị giác Máy tính (TS. Nguyễn Đức Dũng) — YuNet + Time-Adaptive SORT + YCbCr Skin/Optical Flow Liveness + SFace 128-D / FLANN</div>

  <div class="grid">
    <div>
      <div class="card stream-box">
        <img src="/video_feed" alt="Live Kiosk Stream" />
        <div class="toolbar">
          <button onclick="apiAction('/api/toggle_mode')">🖐 Đổi Chế độ: Vẫy tay / Nhìn thẳng</button>
          <button onclick="apiAction('/api/toggle_debug')">🔬 Bật/Tắt Debug CV (Skin + Optical Flow)</button>
          <button onclick="apiAction('/api/toggle_clahe')">☀️ Bật/Tắt YCbCr-CLAHE</button>
          <button onclick="apiAction('/api/toggle_detector')">🎯 Đổi YuNet CNN / Haar Cascade</button>
          <a class="btn btn-green" href="/api/export_xlsx" target="_blank">📥 Tải Báo cáo Excel (.xlsx)</a>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0">📋 Danh sách Sinh viên Đã Đăng ký (<span id="stuCount">0</span>)</h3>
        <table>
          <thead><tr><th>MSSV</th><th>Họ và Tên</th><th>Lớp</th><th>Số mẫu</th><th>Điểm danh hôm nay</th><th>Xóa</th></tr></thead>
          <tbody id="stuTable"></tbody>
        </table>
      </div>
    </div>

    <div>
      <div class="card">
        <h3 style="margin-top:0; color:#38bdf8">➕ Thu thập Khuôn mặt Bạn cùng Lớp (Ngày mai)</h3>
        <label>Danh sách lớp (file Excel .xlsx có cột MSV, Họ tên, Lớp)</label>
        <input type="file" id="roster" accept=".xlsx" />
        <button style="width:100%" onclick="uploadRoster()">📋 Nhập danh sách lớp</button>

        <hr style="border-color:#334155; margin:12px 0" />
        <label>Mã sinh viên (MSV) *</label>
        <input type="text" id="sid" placeholder="VD: 20230001" autocomplete="off" oninput="showName()" />
        <div id="who" style="margin-bottom:10px; font-weight:600"></div>

        <button class="btn-green" style="width:100%; margin-bottom:10px; padding:10px" onclick="enrollWebcam()">
          📸 Chụp nhanh 5 mẫu trực tiếp từ Webcam (~2.5 giây)
        </button>

        <hr style="border-color:#334155; margin:12px 0" />
        <label>Hoặc chọn 1–5 ảnh chân dung bạn gửi qua Zalo:</label>
        <input type="file" id="photos" multiple accept="image/*" />
        <button class="btn-amber" style="width:100%" onclick="enrollUpload()">📤 Đăng ký từ Ảnh tải lên</button>
        <div id="msg"></div>
      </div>
    </div>
  </div>

  <script>
    async function apiAction(url) {
      const r = await fetch(url, {method: 'POST'});
      const d = await r.json();
      document.getElementById('msg').innerText = d.message || 'Đã cập nhật!';
    }
    let students = [];
    const esc = v => String(v ?? '').replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
    function findStudent() {
      const sid = document.getElementById('sid').value.trim().toUpperCase();
      return students.find(s => s.student_id === sid);
    }
    function showName() {
      const s = findStudent();
      const typed = document.getElementById('sid').value.trim();
      document.getElementById('who').innerText = !typed ? ''
        : s ? '✔ ' + s.full_name + (s.class_name ? ' - ' + s.class_name : '') + (s.num_samples ? ' (đã có dữ liệu, chụp sẽ ghi đè)' : '')
        : 'MSV không có trong danh sách lớp';
    }
    async function uploadRoster() {
      const f = document.getElementById('roster').files[0];
      if (!f) { alert('Hãy chọn file Excel (.xlsx)!'); return; }
      const fd = new FormData();
      fd.append('file', f);
      const r = await fetch('/api/import_roster', {method: 'POST', body: fd});
      const d = await r.json();
      document.getElementById('msg').innerText = d.message || d.detail;
      if (r.ok) refreshStudents();
    }
    async function refreshStudents() {
      const r = await fetch('/api/students');
      const list = await r.json();
      students = list;
      showName();
      document.getElementById('stuCount').innerText = list.length;
      const tb = document.getElementById('stuTable');
      tb.innerHTML = list.map(s => `
        <tr>
          <td><b>${esc(s.student_id)}</b></td>
          <td>${esc(s.full_name)}</td>
          <td>${esc(s.class_name)}</td>
          <td>${s.num_samples ? s.num_samples + ' góc' : 'Chưa thu thập'}</td>
          <td class="${s.last_checkin_time ? 'badge-ok' : 'badge-miss'}">
            ${s.last_checkin_time ? '✔ ' + s.last_checkin_time.slice(-8) : 'Chưa điểm danh'}
          </td>
          <td><button class="btn-red" onclick="delStu('${s.student_id}')">Xóa</button></td>
        </tr>`).join('');
    }
    async function enrollWebcam() {
      const sid = document.getElementById('sid').value.trim();
      if (!findStudent()) { alert('Vui lòng nhập MSV có trong danh sách lớp!'); return; }
      document.getElementById('msg').innerText = '⏳ Đang chụp 5 mẫu khuôn mặt từ Webcam (hãy xoay nhẹ đầu)...';
      const fd = new FormData();
      fd.append('student_id', sid);
      const r = await fetch('/api/enroll_webcam', {method: 'POST', body: fd});
      const d = await r.json();
      document.getElementById('msg').innerText = d.message || d.detail;
      if (r.ok) { document.getElementById('sid').value = ''; refreshStudents(); }
    }
    async function enrollUpload() {
      const sid = document.getElementById('sid').value.trim();
      const files = document.getElementById('photos').files;
      if (!findStudent() || files.length === 0) { alert('Nhập MSV có trong danh sách lớp và chọn ít nhất 1 ảnh!'); return; }
      const fd = new FormData();
      fd.append('student_id', sid);
      for (const f of files) fd.append('files', f);
      document.getElementById('msg').innerText = '⏳ Đang trích xuất vector 128-D...';
      const r = await fetch('/api/enroll_upload', {method: 'POST', body: fd});
      const d = await r.json();
      document.getElementById('msg').innerText = d.message || d.detail;
      if (r.ok) { document.getElementById('sid').value = ''; document.getElementById('photos').value = ''; refreshStudents(); }
    }
    async function delStu(sid) {
      if (!confirm('Xóa sinh viên ' + sid + '?')) return;
      await fetch('/api/students/' + encodeURIComponent(sid), {method: 'DELETE'});
      refreshStudents();
    }
    refreshStudents();
    setInterval(refreshStudents, 3000);
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return HTML_PAGE


def _mjpeg_generator():
    rt = get_runtime()
    cam = rt.ensure_camera()
    while True:
        ok, frame, dt, fps = cam.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue
        rt._latest_raw = frame
        out = rt.engine.process_frame(frame, dt=dt, fps=fps)
        hud = rt.renderer.render(out, debug_overlay=rt.engine.debug_overlay)
        ret, jpg = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ret:
            continue
        yield (
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        )


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/students")
def api_list_students() -> JSONResponse:
    rt = get_runtime()
    return JSONResponse(rt.db.list_students())


@app.delete("/api/students/{student_id}")
def api_delete_student(student_id: str) -> Dict[str, object]:
    rt = get_runtime()
    deleted = rt.db.delete_student(student_id)
    rt.engine.reload_database()
    return {"deleted": deleted}


@app.post("/api/toggle_mode")
def api_toggle_mode() -> Dict[str, str]:
    rt = get_runtime()
    m = rt.engine.toggle_greeting_mode()
    return {"message": f"Đã chuyển chế độ chào sang: {m}"}


@app.post("/api/toggle_debug")
def api_toggle_debug() -> Dict[str, str]:
    rt = get_runtime()
    d = rt.engine.toggle_debug_overlay()
    return {"message": f"Chế độ Debug CV: {'BẬT' if d else 'TẮT'}"}


@app.post("/api/toggle_clahe")
def api_toggle_clahe() -> Dict[str, str]:
    rt = get_runtime()
    c = rt.engine.toggle_clahe()
    return {"message": f"Cân bằng sáng YCbCr-CLAHE: {'BẬT' if c else 'TẮT'}"}


@app.post("/api/toggle_detector")
def api_toggle_detector() -> Dict[str, str]:
    rt = get_runtime()
    dt_name = rt.engine.toggle_detector_type()
    return {"message": f"Đã chuyển Detector sang: {dt_name.upper()}"}


def _require_student(rt: WebKioskRuntime, student_id: str) -> Dict[str, str]:
    student = rt.db.get_student(student_id)
    if student is None:
        raise HTTPException(status_code=404, detail="MSV không có trong danh sách lớp.")
    return student


@app.post("/api/import_roster")
def api_import_roster(file: UploadFile = File(...)) -> Dict[str, str]:
    rt = get_runtime()
    try:
        count = import_roster(rt.db, file.file)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được file Excel: {exc}")
    rt.engine.reload_database()
    return {"message": f"✔ Đã nạp {count} sinh viên từ danh sách lớp."}


@app.post("/api/enroll_webcam")
def api_enroll_webcam(
    student_id: str = Form(...),
) -> Dict[str, str]:
    rt = get_runtime()
    student = _require_student(rt, student_id)
    full_name, class_name = student["full_name"], student["class_name"]
    cam = rt.ensure_camera()
    samples = []
    tags = ["frontal_1", "pose_2", "pose_3", "pose_4", "pose_5"]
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
        time.sleep(0.35)

    if not samples:
        raise HTTPException(
            status_code=400,
            detail="Không phát hiện thấy khuôn mặt trước Webcam. Hãy ngồi gần ~70cm và thử lại!",
        )

    cnt = save_enrolled_samples_to_disk_and_db(
        student_id, full_name, class_name, samples, rt.engine.recognizer, rt.db
    )
    rt.engine.reload_database()
    return {"message": f"✔ Đã thu thập & lưu {cnt} góc mặt cho {full_name} ({student_id.upper()})!"}


@app.post("/api/enroll_upload")
async def api_enroll_upload(
    student_id: str = Form(...),
    files: List[UploadFile] = File(...),
) -> Dict[str, str]:
    rt = get_runtime()
    student = _require_student(rt, student_id)
    full_name, class_name = student["full_name"], student["class_name"]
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
        student_id, full_name, class_name, samples, rt.engine.recognizer, rt.db
    )
    rt.engine.reload_database()
    return {"message": f"✔ Đã đăng ký thành công {full_name} ({student_id.upper()}) từ {cnt} ảnh!"}


@app.get("/api/export_xlsx")
def api_export_xlsx() -> FileResponse:
    rt = get_runtime()
    _, xlsx_path = rt.db.export_session_report()
    return FileResponse(
        path=str(xlsx_path),
        filename=xlsx_path.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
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
    print(f"\n🌐 Đang khởi động Web Dashboard tại: {url}\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
