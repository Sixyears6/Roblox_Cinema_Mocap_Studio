# Cài đặt và sử dụng GVHMR trên WSL2

Hướng dẫn cài đặt, chạy và sửa lỗi **GVHMR** trên **WSL2 Ubuntu 24.04** với GPU **NVIDIA RTX 3050 Laptop (4 GB VRAM)**.

Tài liệu này dành riêng cho GVHMR. Trở lại [README chính của Roblox Cinema Mocap Studio](README.md) để xem cách tích hợp kết quả mocap vào Studio.

---

## 1. Cấu trúc thư mục quan trọng

- Thư mục dự án trên Windows: `D:\GVHMR`
- Thư mục dự án trong Ubuntu (WSL2): `/mnt/d/GVHMR`
- Thư mục chứa kết quả tự động xuất sang Windows: `C:\Users\ADMIN\Downloads\GVHMR_Outputs`
- Thư mục kết quả gốc của Web App: `D:\GVHMR\outputs\web_jobs\`
- File mở nhanh trên Windows: `D:\GVHMR\Mo_GVHMR_App.bat`

---

## 2. Cách sử dụng hằng ngày

### Cách 1: Dùng nút mở nhanh trên Windows

1. Mở thư mục `D:\GVHMR` trong Windows Explorer.
2. Bấm đúp `Mo_GVHMR_App.bat`.
3. Chờ cửa sổ dòng lệnh khởi động server, sau đó trình duyệt tự mở `http://127.0.0.1:8000`.
4. Kéo thả video vào giao diện web và bấm **Bat dau xu ly Mocap**.

Giữ cửa sổ dòng lệnh server đang mở trong suốt quá trình sử dụng.

### Cách 2: Chạy thủ công trong Ubuntu

```bash
cd /mnt/d/GVHMR
conda activate gvhmr
python app_gvhmr.py
```

Sau khi terminal báo server đang chạy tại `http://127.0.0.1:8000`, mở Chrome hoặc Edge trên Windows và truy cập địa chỉ đó.

### Cách 3: Chạy bằng CLI

Video quay bằng máy quay đứng yên:

```bash
cd /mnt/d/GVHMR
conda activate gvhmr
python tools/demo/demo.py --video="/mnt/c/Users/ADMIN/Downloads/ten_video.mp4" -s
```

Video có camera di chuyển:

```bash
cd /mnt/d/GVHMR
conda activate gvhmr
python tools/demo/demo.py --video="/mnt/c/Users/ADMIN/Downloads/ten_video.mp4"
```

Mở thư mục kết quả trong Windows:

```bash
explorer.exe outputs/demo/ten_video
```

---

## 3. Cài đặt lại từ đầu

### 3.1. Cài công cụ hệ thống

```bash
sudo apt update
sudo apt install -y ffmpeg git curl
```

### 3.2. Tạo môi trường Conda

```bash
cd /mnt/d/GVHMR
conda create -y -n gvhmr python=3.10
conda activate gvhmr
```

### 3.3. Cài thư viện GVHMR

```bash
pip install -r requirements.txt
pip install -e .
pip install fastapi uvicorn python-multipart
```

Đối với môi trường NVIDIA/CUDA, hãy cài PyTorch bản CUDA phù hợp bằng hướng dẫn chính thức của PyTorch trước hoặc sau khi cài `requirements.txt`. Không tự ý cài trùng PyTorch CPU và PyTorch CUDA.

### 3.4. Kiểm tra checkpoints

Toàn bộ checkpoint phải nằm trong `/mnt/d/GVHMR/inputs/checkpoints/`:

```text
inputs/checkpoints/
├── yolo/yolov8x.pt
├── vitpose/vitpose-h-multi-coco.pth
├── hmr2/epoch=10-step=25000.ckpt
├── gvhmr/gvhmr_siga24_release.ckpt
└── body_models/
    ├── smplx/SMPLX_NEUTRAL.npz
    └── smpl/SMPL_NEUTRAL.pkl
```

Kiểm tra file:

```bash
ls -lh \
  inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz \
  inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl
```

### 3.5. Tải SMPL-X và SMPL

Chỉ chạy lệnh tải khi file tương ứng bị thiếu:

```bash
cd /mnt/d/GVHMR
mkdir -p \
  inputs/checkpoints/body_models/smplx \
  inputs/checkpoints/body_models/smpl

curl -L --fail \
  "https://huggingface.co/camenduru/SMPLer-X/resolve/main/SMPLX_NEUTRAL.npz" \
  -o inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz

curl -L --fail \
  "https://huggingface.co/camenduru/SMPLer-X/resolve/main/SMPL_NEUTRAL.pkl" \
  -o inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl
```

Dung lượng tham khảo:

- `SMPLX_NEUTRAL.npz`: khoảng 104–109 MB.
- `SMPL_NEUTRAL.pkl`: khoảng 236–247 MB.

---

## 4. Tối ưu tốc độ trên RTX 3050 4 GB

Trong giao diện Web App, các thiết lập mặc định khuyến nghị:

- Độ phân giải xử lý: **540p - Nhanh**.
- Chọn **Skip Render** nếu chỉ cần `.pt`, `.npz` hoặc `.json` để đưa vào Blender/Studio.
- Bỏ tích **Skip Render** nếu cần xem video lưới người 3D.
- Tích **Camera đứng yên (`-s`)** nếu máy quay đặt cố định trên chân máy.

Chỉ nên xử lý một video mỗi lần để tránh GPU tranh chấp bộ nhớ.

---

## 5. Các lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `AssertionError` tại `smplx_lite.py` | Thiếu `SMPLX_NEUTRAL.npz` hoặc đặt sai thư mục | Chạy lại lệnh tải ở mục 3.5 và kiểm tra bằng `ls -lh` |
| `FileNotFoundError: ... 'ffmpeg'` | Chưa cài `ffmpeg` trong Ubuntu | `sudo apt update && sudo apt install -y ffmpeg` |
| `AssertionError: Video not found at ...` | Sai đường dẫn hoặc tên file | Dùng `ls -lh /mnt/c/Users/ADMIN/Downloads/*.mp4` hoặc kéo thả video trực tiếp vào Web App |
| `HTTP Error: Method Not Allowed` | Bấm link trực tiếp từ terminal Ubuntu | Mở Chrome/Edge trên Windows và tự gõ `http://127.0.0.1:8000` |
| `Address already in use` | Cổng `8000` đã có server khác | Tắt server cũ hoặc chạy cổng mới: `uvicorn app_gvhmr:app --host 0.0.0.0 --port 8001` |
| Chạy lâu ở `Preprocess` hoặc `Rendering Global` | Video 1080p/60fps, đọc ghi trên `/mnt/d/` hoặc đang render video 3D | Chọn `540p`, bật Skip Render và chuyển video sang ổ nhanh hơn nếu cần |
| `CUDA out of memory` | RTX 3050 có 4 GB VRAM và đang chạy nhiều tác vụ nặng | Đóng Blender/game/app nặng, chỉ xử lý một job, chờ app giải phóng VRAM |

Nếu máy tắt ngang giữa chừng, dọn file tạm GVHMR bằng:

```bash
rm -rf ~/.cache/gvhmr_work/*
```

---

## 6. Quyền sử dụng

GVHMR, HMR2, SMPL và SMPL-X thuộc phạm vi giấy phép **nghiên cứu phi thương mại**.

- Chỉ dùng GVHMR cho học tập, thử nghiệm cá nhân và đối chiếu nghiên cứu.
- Khi xây dựng sản phẩm hoặc dịch vụ thương mại, hãy chuyển lõi AI sang mô hình giấy phép mở như MediaPipe Pose, YOLOX/RT-DETR hoặc mua giấy phép thương mại tương ứng.
