# Image_Processing_TieuLuan_01

Công cụ phục vụ tiểu luận: **Python + Frontend HTML/CSS/JS**.

## ✨ Tính năng
- **Biến đổi cường độ sáng**: Negative, Log, Gamma.
- **Piecewise-linear** (4 chế độ chọn điểm): Manual, Min–Max, Percentile (25/75), Mean±Std.
- **Cân bằng lược đồ xám**: Histogram Equalization (HE), **CLAHE** (clip limit, tile grid).
- **Pipeline thực tế (phần 3)**:
  - Tiền xử lý **biển số xe**: Median → Gamma → CLAHE → Nhị phân.
  - **GIS**: Log (RGB) → HE trên kênh Y → Piecewise (Mean±Std).
  - **Y khoa**: CLAHE (clip=5).
  - **Ảnh tối**: Gamma(0.5) → CLAHE(4.0).
- **Plot** tùy chọn: Histogram trước/sau & đường cong ánh xạ Piecewise.

## 🧱 Kiến trúc

## 🚀 Chạy nhanh (Local)
```bash
# 1) Tạo môi trường
python -m venv .venv

# Windows
.venv\Scripts\activate

# 2) Cài thư viện
pip install -r requirements.txt

# 3) Chạy server (dev)
python backend_app.py
