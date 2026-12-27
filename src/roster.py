"""
Đọc danh sách lớp từ file Excel (.xlsx) và nạp vào CSDL.
Sau khi nạp, lúc thu thập khuôn mặt chỉ cần nhập MSV; Họ tên và Lớp được tra tự động.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Union

from openpyxl import load_workbook

from src.database import AttendanceDatabase

_ALIASES = {
    "student_id": ("msv", "mssv", "masv", "masosv", "masinhvien", "masosinhvien", "studentid"),
    "full_name": ("hovaten", "hoten", "hovatensinhvien", "hotensinhvien", "tensinhvien", "fullname"),
    "last_name": ("hodem", "hovadem", "holot", "ho"),
    "first_name": ("ten",),
    "class_name": ("lop", "tenlop", "lopquanly", "lophanhchinh", "class", "classname"),
}


def _key(value: object) -> str:
    """Chuẩn hóa tiêu đề cột: bỏ dấu, bỏ khoảng trắng và ký tự đặc biệt."""
    text = unicodedata.normalize("NFD", str(value or "").lower().replace("đ", "d"))
    return re.sub(r"[^a-z0-9]", "", text)


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return unicodedata.normalize("NFC", " ".join(str(value).split()))


def _find_columns(row) -> Optional[Dict[str, int]]:
    cols: Dict[str, int] = {}
    for idx, cell in enumerate(row):
        key = _key(cell)
        for field, names in _ALIASES.items():
            if key in names:
                cols.setdefault(field, idx)
    has_name = "full_name" in cols or "first_name" in cols
    return cols if "student_id" in cols and has_name else None


def read_roster(source: Union[str, Path, BinaryIO], default_class: str = "") -> List[Dict[str, str]]:
    """Tự dò dòng tiêu đề (20 dòng đầu của mỗi sheet) rồi đọc các sinh viên bên dưới."""
    wb = load_workbook(source, read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            cols = None
            for i, row in enumerate(rows):
                cols = _find_columns(row)
                if cols or i >= 19:
                    break
            if not cols:
                continue

            students: Dict[str, Dict[str, str]] = {}
            for row in rows:
                def get(field: str) -> str:
                    i = cols.get(field)
                    return _text(row[i]) if i is not None and i < len(row) else ""

                sid = get("student_id").upper().replace(" ", "")
                name = get("full_name") or f"{get('last_name')} {get('first_name')}".strip()
                # MSV được dùng làm tên thư mục nên chỉ nhận chữ, số, '-' và '_'
                if not name or not re.fullmatch(r"[A-Z0-9_-]+", sid):
                    continue
                students[sid] = {
                    "student_id": sid,
                    "full_name": name,
                    "class_name": get("class_name") or default_class,
                }
            return list(students.values())
    finally:
        wb.close()
    raise ValueError("Không tìm thấy dòng tiêu đề có cột MSV và Họ tên trong file Excel.")


def import_roster(
    db: AttendanceDatabase, source: Union[str, Path, BinaryIO], default_class: str = ""
) -> int:
    students = read_roster(source, default_class)
    for st in students:
        db.upsert_student(st["student_id"], st["full_name"], st["class_name"])
    return len(students)
