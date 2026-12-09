# Roblox Cinema Mocap Studio

Ứng dụng chạy trên máy cá nhân, biến **video quay người thật, anime hoặc cảnh phim** thành **animation cho nhân vật Roblox R15**, rồi xuất sang **Blender** (và từ đó vào Roblox Studio).

Không gọi API AI trả phí, không tốn token. Mọi model đều chạy trên máy bạn: GPU qua DirectML (Windows) hoặc CPU.

> Tài liệu này viết cho người mới. Nếu chỉ muốn chạy thử, đọc **mục 2** và **mục 3** là đủ.

---

## Mục lục

1. [Studio làm được gì](#1-studio-làm-được-gì)
2. [Cài đặt](#2-cài-đặt)
3. [Chạy Studio](#3-chạy-studio)
4. [Quy trình dùng từng bước](#4-quy-trình-dùng-từng-bước)
5. [Ba engine quét chuyển động](#5-ba-engine-quét-chuyển-động)
6. [Luồng xử lý bên trong](#6-luồng-xử-lý-bên-trong)
7. [Cấu trúc thư mục và vai trò từng file](#7-cấu-trúc-thư-mục-và-vai-trò-từng-file)
8. [API của server](#8-api-của-server)
9. [Dữ liệu làm việc (`workspace_data/`)](#9-dữ-liệu-làm-việc-workspace_data)
10. [Kiểm thử và CI](#10-kiểm-thử-và-ci)
11. [Lỗi thường gặp](#11-lỗi-thường-gặp)
12. [Quy ước khi đóng góp code](#12-quy-ước-khi-đóng-góp-code)

---

## 1. Studio làm được gì

| Việc | Cách Studio làm |
|---|---|
| Lấy tư thế người từ video | 3 engine: **RTMW3D-X** (server), **MediaPipe Pose** (trình duyệt, offline), **SMPL** (nhập file từ GVHMR/WHAM) |
| Nhiều người trong một cảnh | Theo dõi 2–4 diễn viên, giữ đúng `actor_id` khi đi chéo nhau, bị che, hoặc qua cảnh cắt |
| Video bị cắt cảnh liên tục (anime, phim hành động) | Tự phát hiện điểm cắt cảnh, không nhầm chớp sáng/đánh trúng thành cắt cảnh |
| Thiếu chiều sâu (video 2D) | Dùng **Depth-Anything-V2** để ước lượng trục Z, học dần theo từng clip ngắn |
| Rig R15 khối vuông khác người thật | Bộ giải R15 riêng: IK tay/chân, sửa tỉ lệ giải phẫu, tay khối vuông |
| Tay xuyên vào thân, hai chân dính nhau | Bộ chống xuyên thấu (self-collision) và tách chân theo 3D |
| Rung giật | Bộ lọc One-Euro cho vị trí và quaternion, khoá chân khi đứng trụ |
| Kiểm tra bằng mắt | Viewport 3D (Three.js), timeline, lớp màu độ tin cậy, gắn cờ lỗi từng frame |
| Đưa sang Blender / Roblox | Xuất gói hậu kỳ, mở thẳng trong Blender, chuyển `.blend` sang `.glb` |

---

## 2. Cài đặt

### 2.1. Phần mềm cần có

| Phần mềm | Bắt buộc? | Ghi chú |
|---|---|---|
| **Windows 10/11** | Khuyến nghị | `START_STUDIO.bat` và DirectML chỉ có trên Windows. Linux/macOS chạy được bằng CPU. |
| **Python 3.13** | Có | File `.bat` gọi `py -3.13`. Nếu dùng bản khác, sửa dòng cuối của `START_STUDIO.bat`. |
| **Trình duyệt Chromium** (Chrome, Edge, Brave) | Có | Cần WebGL/WebGPU cho viewport 3D và MediaPipe. |
| **Blender** | Khi muốn xuất | Bản 4.x/5.x. Xem mục 2.4. |
| **Node.js 20+** | Chỉ khi chạy test | Dùng cho các file `tests/*.mjs`. |
| **Card đồ hoạ** | Không | Có GPU (ví dụ RTX 3050 4 GB) thì nhanh hơn nhiều. Không có thì chạy CPU. |

### 2.2. Cài thư viện Python

Mở PowerShell trong thư mục dự án:

```powershell
py -3.13 -m pip install -r requirements.txt
```

`requirements.txt` gồm: `numpy`, `opencv-python`, `Pillow`, `rtmlib`, và **`onnxruntime-directml`** trên Windows (hoặc `onnxruntime` thường trên hệ khác). Không cài cả hai bản onnxruntime cùng lúc vì chúng ghi đè nhau.

PyTorch **không** cần. Chỉ cài khi bạn muốn chạy GVHMR/WHAM trực tiếp trên GPU CUDA (xem mục 5.3).

### 2.3. Model AI

| Model | Ở đâu | Cách có |
|---|---|---|
| **YOLOX + RTMW3D-X** (phát hiện người + tư thế 3D) | Bộ nhớ đệm của `rtmlib` | **Tự tải lần chạy đầu tiên**, cần mạng đúng một lần. Sau đó chạy offline. |
| **Depth-Anything-V2-Small** | `models/depth_anything_v2_small.onnx` | **Không có sẵn trong repo** (file ~95 MB). Tải bản ONNX về và đặt đúng đường dẫn này. Thiếu file thì Studio vẫn chạy, chỉ tắt phần học chiều sâu. |
| **MediaPipe Pose Landmarker Heavy** | `vendor/mediapipe/` | Có sẵn trong repo. Hỏng/thiếu thì chạy `py -3.13 scripts/setup_mediapipe_offline.py`. |
| **Three.js 0.169.0** | `vendor/three/` | Có sẵn (giấy phép MIT). |

### 2.4. Blender

Server tìm `blender.exe` theo thứ tự:

1. Biến môi trường `BLENDER_PATH`
2. Bản cài từ Microsoft Store
3. Lệnh `blender` trong `PATH`
4. `C:\Program Files\Blender Foundation\Blender *` (lấy bản mới nhất)
5. Thư viện Steam

Cài ở chỗ khác thì đặt biến môi trường, ví dụ:

```powershell
setx BLENDER_PATH "D:\Apps\Blender\blender.exe"
```

Đóng và mở lại cửa sổ terminal sau khi `setx`.

### 2.5. Rig mặc định

Rig R15 dùng sẵn nằm trong `assets/mrxeno_r15_rig/`. Thông số xương, giới hạn góc khớp và bảng ánh xạ 19 khớp R15 nằm trong `rig_config.json`. Muốn đổi rig, tải file lên qua giao diện (`/api/upload_asset`) thay vì sửa trực tiếp thư mục này.

---

## 3. Chạy Studio

### Cách 1: nhấn đúp `START_STUDIO.bat`

Script sẽ:

1. Tắt tiến trình cũ còn giữ cổng **8765** (nếu có).
2. Sau 2 giây tự mở trình duyệt tới **http://localhost:8765**.
3. Chạy `py -3.13 -m backend.server`, nạp RTMW3D-X lên GPU (mất khoảng 5 giây).

Giữ cửa sổ đen mở trong lúc dùng. Đóng cửa sổ đó là tắt server.

### Cách 2: chạy bằng lệnh

```powershell
cd đường\dẫn\tới\Roblox_Cinema_Mocap_Studio
py -3.13 -m backend.server
```

Phải chạy từ **thư mục gốc dự án** và dùng `-m backend.server` (không chạy `python backend/server.py`), nếu không các lệnh `import backend...` sẽ lỗi.

Kiểm tra server sống: mở http://localhost:8765/api/health.

---

## 4. Quy trình dùng từng bước

1. **Nạp video** (hoặc ảnh) vào Studio.
2. **Chọn engine quét**: Auto Fusion (mặc định), RTMW3D, MediaPipe Local hoặc Cinema SMPL. Xem mục 5 để chọn.
3. **Bấm Quét.** Theo dõi tiến độ trên thanh trạng thái. Có thể huỷ giữa chừng.
4. **Xem lại trên viewport 3D.** Kéo timeline để xem từng frame. Khớp xương được tô màu theo độ tin cậy: màu càng xấu thì AI càng đoán mò.
5. **Gắn cờ frame lỗi** bằng công cụ Manual QA. Cờ được lưu theo từng clip trong `localStorage` của trình duyệt, nên tải lại trang không mất.
6. **Sửa** những đoạn đã gắn cờ. Các sửa đổi được ghi vào `workspace_data/03_postprocess/`.
7. **Xuất**: tải gói hậu kỳ, hoặc bấm mở thẳng trong Blender. Từ Blender có thể xuất `.glb`/`.fbx` để đưa vào Roblox Studio.

---

## 5. Ba engine quét chuyển động

Studio **không bao giờ tự đổi engine** bạn đã chọn. Nếu engine chưa sẵn sàng, nút Quét bị chặn và hiện lý do. Chỉ khi bạn bấm nút riêng "Chạy RTMW3D lần này" thì mới chuyển sang RTMW3D.

### 5.1. RTMW3D-X (chạy trên server)

- Dùng `rtmlib`: YOLOX tìm người, RTMPose3d lấy 3D keypoint toàn thân.
- Thứ tự thiết bị: CUDA → DirectML (tự chọn card mạnh nhất) → CPU.
- Hợp với video thường, nhiều người, cảnh rộng.

### 5.2. MediaPipe Local (chạy trong trình duyệt)

- Toàn bộ WASM và model `pose_landmarker_heavy.task` tải từ `/vendor/mediapipe/`, **không gọi CDN** nào.
- Khởi tạo qua từng bước, lỗi ở bước nào báo đúng bước đó:
  `probe` (server thấy file) → `assets` (trình duyệt tải được, đúng MIME) → `module import` → `WASM` → `landmarker GPU` → `landmarker CPU` (chỉ khi GPU lỗi) → `ready`.
- Chỉ nhận **video**, không nhận ảnh tĩnh.
- Hợp với cận cảnh một người.

### 5.3. Cinema SMPL (GVHMR / WHAM)

- Cho kết quả mượt nhất vì có xoay khớp thật và quỹ đạo gốc tách khỏi camera.
- Hai cách dùng:
  - **Nhập file** `.npz` / `.json` đã chạy sẵn (ví dụ trên Google Colab) qua `/api/import_smpl`.
  - **Chạy trực tiếp** nếu máy có PyTorch + CUDA + GVHMR/WHAM; đặt lệnh chạy trong biến `GVHMR_CMD` hoặc `WHAM_CMD`.
- Máy không có CUDA: báo trạng thái rõ ràng và gợi ý dùng RTMW3D, không crash.

### 5.4. Auto Fusion

Gộp RTMW3D-X + MediaPipe + SMPL (nếu có) theo 2 lượt, an toàn cho card 4 GB VRAM. Chấm điểm từng nhóm khớp rồi chọn nguồn tốt nhất cho từng đoạn. Khi hai người đi chéo nhau làm ID mơ hồ, khoá không dùng MediaPipe ở đoạn đó. Ở điểm cắt cảnh, ngắt nội suy để không "trượt" tư thế từ cảnh này sang cảnh kia.

---

## 6. Luồng xử lý bên trong

```mermaid
flowchart TD
    A["Video đầu vào"] --> B["Phát hiện cắt cảnh"]
    B --> C["Tìm người: YOLOX + lọc bbox"]
    C --> D["Theo dõi nhiều diễn viên + Re-ID"]
    D --> E["Tư thế 3D: RTMW3D / MediaPipe / SMPL"]
    E --> F["Chiều sâu: Depth-Anything-V2 + học theo clip"]
    F --> G["Chấm điểm, khử gai, lọc One-Euro, khoá chân"]
    G --> H["Giải rig R15: IK, sửa giải phẫu, tay khối"]
    H --> I["Chống xuyên thấu + tách chân"]
    I --> J["Viewport 3D, timeline, Manual QA"]
    J --> K["Xuất Blender / GLB / Roblox"]
```

Khung chung giữa các bước là **schema `mocap_v2`** (`backend/motion/mocap_schema.py`). Một frame có thể chứa quaternion xoay khớp `[x, y, z, w]` (từ SMPL) hoặc 3D keypoint kèm độ tin cậy từng khớp (từ RTMW3D/MediaPipe). Schema vẫn đọc được file `last_mocap.json` kiểu cũ (11 hoặc 19 khớp dạng góc Euler).

---

## 7. Cấu trúc thư mục và vai trò từng file

```text
Roblox_Cinema_Mocap_Studio/
├── START_STUDIO.bat      Khởi động nhanh trên Windows
├── requirements.txt      Thư viện Python
├── package.json          "type": "module" cho test Node.js
├── rig_config.json       Cấu hình rig R15
├── code_hygiene.md       Quy tắc viết code (test kiểm tra tự động)
├── backend/              Server Python + AI
├── frontend/             Giao diện web + bộ giải rig
├── scripts/              Script tiện ích
├── tests/                Bộ kiểm thử
├── vendor/               Three.js, MediaPipe (offline)
├── assets/               Rig mặc định
└── workspace_data/       Dữ liệu làm việc (không đưa lên git)
```

### 7.1. `backend/`

| File | Vai trò |
|---|---|
| `server.py` | HTTP server cổng 8765. Phục vụ giao diện (đúng MIME cho `.mjs`, `.wasm`), nhận lệnh quét, chạy AI, lưu kết quả, gọi Blender. Mọi lần chạy GPU đi qua một khoá chung để không tràn VRAM. |
| `motion/mocap_schema.py` | Định nghĩa và kiểm tra schema `mocap_v2`, đọc định dạng cũ. |
| `motion/motion_filters.py` | Bộ lọc One-Euro cho số, vị trí 3D và quaternion (SLERP, giữ cùng bán cầu). IK chân 2 xương, phát hiện chân trụ, khoá chân có ease-in/ease-out. |
| `motion/rsi_engine.py` | Phân loại video theo phong cách/cỡ cảnh/kiểu chuyển động để chọn cấu hình; chấm điểm lỗi chuyển động (0–100); khử gai; căn tay chân 3D theo keypoint 2D; ghi nhớ cách bạn sửa để áp dụng cho video cùng loại sau này. |
| `motion/smpl_loader.py` | Đọc `.npz`/`.json` từ GVHMR/WHAM. Dò PyTorch/CUDA mà không import thư viện nặng. |
| `motion/smpl_engine.py` | Chuyển SMPL sang `mocap_v2`: 24 khớp quaternion, quỹ đạo gốc theo không gian thế giới, xác suất chạm đất của gót/mũi chân. |
| `vision/actor_tracker.py` | Theo dõi nhiều người kiểu ByteTrack: lọc Kalman + ghép Hungarian (IoU và chuyển động) + Re-ID màu. Giữ "kho người bị mất" để nhận lại sau cắt cảnh. |
| `vision/bbox_filter.py` | Lọc khung người: giữ người ở xa (cao ≥ 6% khung hình), cảnh chỉ thấy chân hoặc quay lưng; loại logo/watermark đứng yên ở góc trên. |
| `vision/reid_matcher.py` | So màu áo phần thân trên/dưới (histogram HSV) để không tráo ID khi đánh nhau hoặc đi chéo. |
| `vision/shot_cut_detector.py` | Phát hiện cắt cảnh bằng màu + cạnh. Bỏ qua chớp sáng một frame, sét, đèn flash, lia máy nhanh. |
| `vision/depth_fusion.py` | Chạy Depth-Anything-V2 và trộn chiều sâu vào chuỗi khớp tay chân. |
| `vision/depth_curriculum.py` | Học chiều sâu theo từng clip ngắn qua 3 giai đoạn **LOCK → CALIBRATE → FLEX**. Clip đang quét dùng thước đo cũ; clip sau mới dùng thước đo vừa học. Chỉ mở chuyển động linh hoạt khi độ sâu ổn định qua nhiều clip. |

### 7.2. `frontend/`

| File | Vai trò |
|---|---|
| `index.html`, `styles.css`, `ui-layout.js` | Giao diện, bố cục các panel. |
| `app.js` | Điều phối chính: video, engine, bộ giải, timeline, xuất file. |
| `engine_select.js` | Chọn engine, quyết định nút Quét đi đường nào (`mediapipe` / `server` / `blocked`). |
| `mediapipe_offline.js` | Nạp và chạy MediaPipe offline theo từng bước, báo đúng bước lỗi. |
| `timeline_ui.js` | Timeline, tua frame, keyframe. |
| `confidence_overlay.js` | Tô màu khớp theo độ tin cậy. |
| `manual_qa_flags.js` | Gắn cờ lỗi và đánh dấu keyframe theo clip; trạng thái 3 lượt của Auto Fusion. |
| `exporters/exporters.js` | Đóng gói dữ liệu animation để xuất. |

### 7.3. `frontend/solvers/` (bộ giải rig R15)

| File | Vai trò |
|---|---|
| `rig_solver.js` | Bộ giải chính: keypoint → góc xoay từng khớp R15. |
| `kalidokit_r15.js` | Tính góc khớp theo chuẩn R15. |
| `openrig_ik_solver.js` | IK 2 xương (Damped Least-Squares, chuyển thể MIT từ openrig-studio). Khuỷu 0–150°, gối −150–0°. Giữ sạch các tư thế giơ tay qua đầu, bắt chéo, quỳ sâu, không lật tay ra sau. |
| `blocky_arm_solver.js` | Giải riêng cho tay khối vuông của Roblox. |
| `arm_humanize.js` | Làm tay tự nhiên, tránh gập ngược hoặc xoắn quá mức. |
| `r15_anatomy_fix.js` | Sửa lệch giải phẫu khi đổi tỉ lệ người thật sang R15. |
| `self_collision_solver.js` | Đẩy tay ra khỏi thân/đầu, tách ống chân. |
| `collision_guard.js` | Kiểm tra dữ liệu đầu vào, chụp snapshot quaternion và khôi phục khớp nếu ra NaN. |
| `leg_separation.js` | Tách hai chân theo khoảng cách 3D thật, tối đa 0,25 rad mỗi frame, không đẩy chân đang trụ. |
| `pose_hold.js` | Giữ tư thế theo 6 nhóm khớp khi bị che. |
| `limb_hypothesis.js` | Đoán hướng chi khi dữ liệu mơ hồ (trước hay sau người). |
| `multi_engine_fusion.js` | Logic Auto Fusion (mục 5.4). |
| `motion_filters.js` | Lọc mượt phía trình duyệt. |
| `shot_framing.js`, `shot_root.js` | Khung hình và gốc toạ độ nhân vật theo từng cảnh. |
| `frame_contract.js` | Chuẩn dữ liệu frame/diễn viên giữa backend, bộ giải và giao diện; loại "người ma". |
| `studio_bridge.js` | Cầu nối viewport, bộ giải và server. |

### 7.4. `scripts/`

| File | Vai trò |
|---|---|
| `setup_mediapipe_offline.py` | Tải lại gói MediaPipe vào `vendor/mediapipe/`. |
| `export_blend_to_glb.py` | Chạy trong Blender để chuyển `.blend` sang `.glb`. |
| `bake_human_arms.mjs`, `bake_package_arms.mjs` | Bake chuyển động tay vào gói xuất. |
| `diag_anime_a2.py` | Chẩn đoán chất lượng trên clip anime mẫu. |

---

## 8. API của server

| Phương thức | Đường dẫn | Việc |
|---|---|---|
| GET | `/api/health` | Kiểm tra server và trạng thái model |
| POST | `/api/analyze_start` | Bắt đầu quét (chạy nền) |
| GET | `/api/analyze_status` | Tiến độ quét |
| GET | `/api/analyze_cancel` | Huỷ quét |
| POST | `/api/analyze_media` | Quét trực tiếp một media |
| POST | `/api/import_smpl` | Nhập kết quả GVHMR/WHAM |
| GET | `/api/latest_mocap` | Lấy kết quả mocap mới nhất |
| POST | `/api/save_mocap` | Lưu mocap |
| GET/POST | `/api/scene_set` | Đọc/ghi cấu hình cảnh |
| GET | `/api/postprocess_fixes` | Lấy các sửa đổi hậu kỳ |
| POST | `/api/export_postprocess_package` | Xuất gói hậu kỳ |
| POST | `/api/open_in_blender` | Mở kết quả trong Blender |
| GET | `/api/default_asset` | Rig mặc định |
| POST | `/api/upload_asset` | Tải rig/model của bạn lên |
| POST | `/api/save_diagnostic_log` | Lưu log chẩn đoán |

---

## 9. Dữ liệu làm việc (`workspace_data/`)

Thư mục này nằm trong `.gitignore`, chỉ có trên máy bạn.

| Thư mục | Chứa |
|---|---|
| `01_ai_memory/` | Bộ nhớ học từ những lần bạn sửa (`rsi_engine.py`) |
| `02_latest_scan/` | Kết quả quét gần nhất |
| `03_postprocess/` | Ảnh chụp, sửa đổi hậu kỳ |
| `04_exports_blender/` | File `.blend` và script Blender đã xuất |

Muốn "reset" Studio về trạng thái sạch: tắt server rồi xoá thư mục này. Studio tự tạo lại khi chạy.

---

## 10. Kiểm thử và CI

Chạy toàn bộ trên máy (cần Python và Node.js):

```powershell
py -3.13 tests/run_all_tests.py
```

Chạy riêng một nhóm:

```powershell
py -3.13 -m unittest -v tests/test_motion_filters.py
node --test tests/test_self_collision_solver.mjs
```

GitHub Actions (`.github/workflows/ci.yml`) chạy ở mỗi lần push/PR vào `main` trên Ubuntu với Python 3.12 + Node 20, gồm: kiểm tra quy tắc code, test frontend (rig, chống xuyên thấu, giải phẫu, Manual QA, MediaPipe) và test backend thuần Python (schema, bộ lọc, hồi quy, MIME). Test cần GPU hoặc Blender chỉ chạy được trên máy bạn.

---

## 11. Lỗi thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `py` không nhận `-3.13` | Chưa cài Python 3.13, hoặc sửa `START_STUDIO.bat` sang bản bạn có. |
| Cổng 8765 bận | Chạy lại `START_STUDIO.bat` (tự tắt tiến trình cũ), hoặc tắt bằng Task Manager. |
| Lần đầu quét rất lâu / báo lỗi tải | `rtmlib` đang tải model YOLOX + RTMW3D. Cần mạng ở lần đầu. |
| Không có chiều sâu 3D | Thiếu `models/depth_anything_v2_small.onnx` (xem mục 2.3). |
| MediaPipe báo lỗi ở bước `assets` | Trình duyệt không tải được file trong `vendor/mediapipe/`. Chạy `scripts/setup_mediapipe_offline.py`. |
| MediaPipe chạy CPU, chậm | GPU/WebGL lỗi nên tự chuyển CPU. Cập nhật driver hoặc bật tăng tốc phần cứng trong trình duyệt. |
| Không mở được Blender | Đặt `BLENDER_PATH` (mục 2.4). |
| Cài cả `onnxruntime` và `onnxruntime-directml` | Gỡ cả hai rồi cài lại theo `requirements.txt`. |
| `ModuleNotFoundError: backend` | Chạy từ thư mục gốc với `py -3.13 -m backend.server`. |

---

## 12. Quy ước khi đóng góp code

- Đọc `code_hygiene.md` trước khi sửa. `tests/test_code_hygiene.py` kiểm tra tự động trên CI.
- Mỗi sửa đổi đi kèm test tương ứng trong `tests/`.
- Làm trên nhánh riêng (`fix/...`, `feat/...`), mở Pull Request vào `main`, chờ CI xanh rồi mới gộp.
- Không commit `workspace_data/`, `assets/_archive/`, `__pycache__/`, model `.onnx` lớn.
