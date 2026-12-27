"""
Quản lý Cơ sở dữ liệu SQLite đa luồng (WAL Mode) & Xuất báo cáo Điểm danh (CSV UTF-8-SIG + Excel .xlsx).
Lược đồ 3 bảng chuẩn hóa:
- students: Thông tin sinh viên & ảnh đại diện chuẩn 112x112.
- face_embeddings: Nhiều vector góc mặt (128-D float32) cho mỗi sinh viên.
- attendance_logs: Nhật ký điểm danh kèm điểm Cosine, khoảng cách cm, chế độ chào & ảnh chụp.
"""

from __future__ import annotations

import csv
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from src.config_loader import DB_PATH, EXPORTS_DIR, ensure_data_dirs
from src.recognizer import EnrolledVectorRecord


class AttendanceDatabase:
    """Lớp truy cập SQLite an toàn đa luồng cho cả Desktop Kiosk và Web Portal."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        ensure_data_dirs()
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    class_name TEXT DEFAULT '',
                    avatar_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    pose_tag TEXT DEFAULT 'frontal',
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS attendance_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_date TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    checkin_time TEXT NOT NULL,
                    cosine_score REAL NOT NULL,
                    distance_cm REAL NOT NULL,
                    greeting_type TEXT NOT NULL,
                    snapshot_path TEXT DEFAULT '',
                    FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_logs_session_date
                    ON attendance_logs(session_date, student_id);
                """
            )

    def upsert_student(
        self,
        student_id: str,
        full_name: str,
        class_name: str = "",
        avatar_path: str = "",
    ) -> None:
        sid = student_id.strip().upper()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO students (student_id, full_name, class_name, avatar_path, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    class_name = CASE WHEN excluded.class_name != '' THEN excluded.class_name ELSE students.class_name END,
                    avatar_path = CASE WHEN excluded.avatar_path != '' THEN excluded.avatar_path ELSE students.avatar_path END
                """,
                (sid, full_name.strip(), class_name.strip(), avatar_path, now_str),
            )

    def save_student_embeddings(
        self,
        student_id: str,
        embeddings: Sequence[Tuple[str, np.ndarray]],
        replace_existing: bool = True,
    ) -> int:
        sid = student_id.strip().upper()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            if replace_existing:
                conn.execute("DELETE FROM face_embeddings WHERE student_id = ?", (sid,))
            count = 0
            for pose_tag, vec in embeddings:
                arr = np.asarray(vec, dtype=np.float32).ravel()
                norm = float(np.linalg.norm(arr))
                if norm > 1e-6:
                    arr = arr / norm
                conn.execute(
                    """
                    INSERT INTO face_embeddings (student_id, pose_tag, embedding_blob, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sid, pose_tag, arr.tobytes(), now_str),
                )
                count += 1
        return count

    def delete_student(self, student_id: str) -> bool:
        sid = student_id.strip().upper()
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM students WHERE student_id = ?", (sid,))
            return cur.rowcount > 0

    def bulk_delete_students(self, student_ids: Sequence[str]) -> int:
        cleaned = [s.strip().upper() for s in student_ids if s and s.strip()]
        if not cleaned:
            return 0
        placeholders = ",".join("?" for _ in cleaned)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM students WHERE student_id IN ({placeholders})",
                cleaned,
            )
            return int(cur.rowcount)

    def delete_attendance_log(self, log_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM attendance_logs WHERE id = ?", (int(log_id),))
            return cur.rowcount > 0

    def clear_session_logs(self, session_date: Optional[str] = None) -> int:
        date_str = session_date or datetime.now().strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM attendance_logs WHERE session_date = ?", (date_str,))
            return int(cur.rowcount)

    def list_session_dates(self, limit: int = 60) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    session_date,
                    COUNT(DISTINCT student_id) AS present_students,
                    COUNT(id) AS total_logs,
                    MIN(checkin_time) AS first_checkin,
                    MAX(checkin_time) AS last_checkin
                FROM attendance_logs
                GROUP BY session_date
                ORDER BY session_date DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        sid = student_id.strip().upper()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE student_id = ?", (sid,)
            ).fetchone()
            return dict(row) if row else None

    def list_students(self, session_date: Optional[str] = None) -> List[Dict[str, Any]]:
        date_str = session_date or datetime.now().strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.student_id,
                    s.full_name,
                    s.class_name,
                    s.avatar_path,
                    s.created_at,
                    COUNT(DISTINCT e.id) AS num_samples,
                    MAX(l.checkin_time) AS last_checkin_time,
                    MAX(l.cosine_score) AS best_score
                FROM students s
                LEFT JOIN face_embeddings e ON s.student_id = e.student_id
                LEFT JOIN attendance_logs l
                    ON s.student_id = l.student_id AND l.session_date = ?
                GROUP BY s.student_id
                ORDER BY s.student_id ASC
                """,
                (date_str,),
            ).fetchall()
            return [dict(r) for r in rows]

    def load_all_vector_records(self) -> List[EnrolledVectorRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.student_id,
                    s.full_name,
                    s.class_name,
                    e.pose_tag,
                    e.embedding_blob
                FROM face_embeddings e
                JOIN students s ON s.student_id = e.student_id
                ORDER BY s.student_id ASC, e.id ASC
                """
            ).fetchall()

        records: List[EnrolledVectorRecord] = []
        for r in rows:
            vec = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
            records.append(
                EnrolledVectorRecord(
                    student_id=r["student_id"],
                    full_name=r["full_name"],
                    class_name=r["class_name"] or "",
                    pose_tag=r["pose_tag"] or "frontal",
                    embedding=vec,
                )
            )
        return records

    def log_attendance(
        self,
        student_id: str,
        cosine_score: float,
        distance_cm: float,
        greeting_type: str,
        snapshot_path: str = "",
        session_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = student_id.strip().upper()
        now = datetime.now()
        date_str = session_date or now.strftime("%Y-%m-%d")
        time_str = now.strftime("%Y-%m-%d %H:%M:%S")

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO attendance_logs
                    (session_date, student_id, checkin_time, cosine_score, distance_cm, greeting_type, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    date_str,
                    sid,
                    time_str,
                    float(cosine_score),
                    float(distance_cm),
                    greeting_type,
                    snapshot_path,
                ),
            )
            student = conn.execute(
                "SELECT full_name, class_name, avatar_path FROM students WHERE student_id = ?",
                (sid,),
            ).fetchone()

        return {
            "log_id": cur.lastrowid,
            "session_date": date_str,
            "student_id": sid,
            "full_name": student["full_name"] if student else sid,
            "class_name": student["class_name"] if student else "",
            "avatar_path": student["avatar_path"] if student else "",
            "checkin_time": time_str,
            "cosine_score": float(cosine_score),
            "distance_cm": float(distance_cm),
            "greeting_type": greeting_type,
            "snapshot_path": snapshot_path,
        }

    def get_session_logs(
        self, session_date: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        date_str = session_date or datetime.now().strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    l.id,
                    l.session_date,
                    l.student_id,
                    s.full_name,
                    s.class_name,
                    s.avatar_path,
                    l.checkin_time,
                    l.cosine_score,
                    l.distance_cm,
                    l.greeting_type,
                    l.snapshot_path
                FROM attendance_logs l
                JOIN students s ON s.student_id = l.student_id
                WHERE l.session_date = ?
                ORDER BY l.id DESC
                LIMIT ?
                """,
                (date_str, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_present_student_count(self, session_date: Optional[str] = None) -> int:
        date_str = session_date or datetime.now().strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(DISTINCT student_id) AS cnt FROM attendance_logs WHERE session_date = ?",
                (date_str,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def export_session_report(
        self,
        session_date: Optional[str] = None,
        output_dir: Optional[Path] = None,
        class_filter: Optional[str] = None,
    ) -> Tuple[Path, Path]:
        """
        Xuất bảng tổng hợp điểm danh của buổi học ra cả 2 định dạng:
        1. File CSV mã hóa UTF-8-SIG (mở thẳng bằng Microsoft Excel hiển thị chuẩn tiếng Việt).
        2. File Excel (.xlsx) định dạng chuyên nghiệp có tô màu Có mặt / Vắng mặt.
        """
        date_str = session_date or datetime.now().strftime("%Y-%m-%d")
        ts_suffix = datetime.now().strftime("%H%M%S")
        out_dir = output_dir or EXPORTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        students = self.list_students(session_date=date_str)
        if class_filter and class_filter.strip().upper() != "ALL":
            target_cls = class_filter.strip().upper()
            students = [
                s for s in students if (s.get("class_name") or "").strip().upper() == target_cls
            ]
        logs = self.get_session_logs(session_date=date_str, limit=5000)

        # Lấy bản ghi điểm danh đầu tiên (hoặc tốt nhất) trong ngày của từng sinh viên
        first_log_by_sid: Dict[str, Dict[str, Any]] = {}
        for lg in reversed(logs):
            sid = lg["student_id"]
            if sid not in first_log_by_sid:
                first_log_by_sid[sid] = lg

        csv_path = out_dir / f"DiemDanh_{date_str}_{ts_suffix}.csv"
        xlsx_path = out_dir / f"DiemDanh_{date_str}_{ts_suffix}.xlsx"

        headers = [
            "STT",
            "MSSV",
            "Họ và Tên",
            "Lớp",
            "Trạng thái",
            "Thời gian điểm danh",
            "Độ tương đồng Cosine",
            "Khoảng cách (cm)",
            "Phương thức chào",
        ]

        rows_data: List[List[Any]] = []
        present_cnt = 0
        for idx, st in enumerate(students, start=1):
            sid = st["student_id"]
            lg = first_log_by_sid.get(sid)
            if lg is not None:
                present_cnt += 1
                status = "CÓ MẶT"
                ctime = lg["checkin_time"]
                cscore = f"{lg['cosine_score']:.4f}"
                dist = f"{lg['distance_cm']:.1f}"
                gmode = lg["greeting_type"]
            else:
                status = "VẮNG MẶT"
                ctime = ""
                cscore = ""
                dist = ""
                gmode = ""
            rows_data.append(
                [idx, sid, st["full_name"], st["class_name"], status, ctime, cscore, dist, gmode]
            )

        # 1. Ghi CSV UTF-8-SIG
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows_data)

        # 2. Ghi Excel .xlsx định dạng bảng biểu
        wb = Workbook()
        ws = wb.active
        ws.title = f"DiemDanh_{date_str}"

        title_font = Font(name="Segoe UI", size=13, bold=True, color="FFFFFF")
        title_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
        ws.merge_cells("A1:I1")
        ws["A1"] = f"BÁO CÁO ĐIỂM DANH LỚP HỌC - NGÀY {date_str} (Có mặt: {present_cnt}/{len(students)})"
        ws["A1"].font = title_font
        ws["A1"].fill = title_fill
        ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 28

        hdr_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
        hdr_fill = PatternFill(start_color="2E5B88", end_color="2E5B88", fill_type="solid")
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=2, column=col_idx)
            cell.font = hdr_font
            cell.fill = hdr_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")

        ok_fill = PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid")
        miss_fill = PatternFill(start_color="FCE8E6", end_color="FCE8E6", fill_type="solid")

        for r_idx, row_vals in enumerate(rows_data, start=3):
            ws.append(row_vals)
            status_cell = ws.cell(row=r_idx, column=5)
            if row_vals[4] == "CÓ MẶT":
                status_cell.fill = ok_fill
                status_cell.font = Font(name="Segoe UI", size=10, bold=True, color="137333")
            else:
                status_cell.fill = miss_fill
                status_cell.font = Font(name="Segoe UI", size=10, bold=True, color="C5221F")

        col_widths = [6, 14, 26, 14, 14, 22, 20, 18, 18]
        for i, w in enumerate(col_widths, start=1):
            col_letter = chr(ord("A") + i - 1)
            ws.column_dimensions[col_letter].width = w

        wb.save(str(xlsx_path))
        return csv_path, xlsx_path
