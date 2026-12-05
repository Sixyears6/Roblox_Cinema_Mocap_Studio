# Roblox Cinema Mocap Studio

Studio quét video thành mocap R15, học chiều sâu từng clip ngắn, rồi xuất sang Blender và Roblox.

Chạy trên Windows: mở `START_STUDIO.bat`. Trang studio ở `http://localhost:8765`.

Cần Python 3.13, OpenCV, ONNX Runtime và file `models/depth_anything_v2_small.onnx`. Rig mặc định nằm trong `assets/mrxeno_r15_rig/`.

Blender: server tự tìm bản Microsoft Store, `blender` trong PATH, `Program Files\Blender Foundation\Blender *` (lấy bản mới nhất) và Steam. Cài chỗ khác thì đặt biến môi trường `BLENDER_PATH` trỏ tới `blender.exe`.

Three.js 0.169.0 đã đóng gói sẵn trong `vendor/three/` (giấy phép MIT), nên giao diện 3D và quét GPU chạy được khi không có mạng. Riêng pose MediaPipe trên trình duyệt và font chữ vẫn tải từ mạng.

Không gồm ảnh quét riêng trong `workspace_data/` và bản lưu cũ trong `assets/_archive/`.
