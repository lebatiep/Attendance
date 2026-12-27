# Thư mục Dữ liệu Khuôn mặt Đã Đăng ký (`enrolled_faces`)

Mỗi sinh viên khi đăng ký qua `enroll_app.py`, `web_app.py`, hoặc nhập ảnh hàng loạt qua `enroll_from_folder.py` sẽ có 1 thư mục con dạng:
`data/enrolled_faces/<MSSV>/`
- `aligned_01.jpg` ... `aligned_05.jpg`: Ảnh khuôn mặt đã căn chỉnh Affine `112x112` theo 5 điểm Facial Landmarks.
- `raw_01.jpg` ... `raw_05.jpg`: Ảnh khung hình gốc phục vụ chạy thực nghiệm (Haar vs. YuNet, YCbCr-CLAHE Ablation, ROC/PR Curve).

Bạn cũng có thể tạo sẵn thư mục `data/enrolled_faces/<MSSV>_<Ho_Ten>/` chứa các ảnh chân dung các bạn trong lớp gửi qua Zalo rồi chạy:
```bash
python enroll_app.py --import-folder data/incoming_photos
```
để nạp hàng loạt vào cơ sở dữ liệu `data/attendance.db`!
