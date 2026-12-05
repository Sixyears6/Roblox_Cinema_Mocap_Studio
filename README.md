# Roblox Cinema Mocap Studio

Studio quét video thành mocap R15, học chiều sâu từng clip ngắn, rồi xuất sang Blender và Roblox.

Chạy trên Windows: mở `START_STUDIO.bat`. Trang studio ở `http://localhost:8765`.

Cần Python 3.13, OpenCV, ONNX Runtime và file `models/depth_anything_v2_small.onnx`. Rig mặc định nằm trong `assets/mrxeno_r15_rig/`.

Không gồm ảnh quét riêng trong `workspace_data/` và bản lưu cũ trong `assets/_archive/`.
