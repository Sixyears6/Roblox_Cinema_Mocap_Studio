"""One-command setup to download offline MediaPipe Pose and Hand Landmarker assets.

Downloads the official MediaPipe Tasks Vision bundle, WASM runtime, and
pose_landmarker_heavy.task, and hand_landmarker.task into vendor/mediapipe/ so
Auto Fusion Pass 2 and live VRM finger retargeting run offline on localhost:8765.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MP_DIR = REPO_ROOT / "vendor" / "mediapipe"
WASM_DIR = MP_DIR / "wasm"

USER_AGENT = "RobloxCinemaMocapStudio-OfflineSetup/1.0"

FILES_TO_DOWNLOAD = [
    (
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs",
        MP_DIR / "vision_bundle.mjs",
    ),
    (
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_internal.js",
        WASM_DIR / "vision_wasm_internal.js",
    ),
    (
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_internal.wasm",
        WASM_DIR / "vision_wasm_internal.wasm",
    ),
    (
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_nosimd_internal.js",
        WASM_DIR / "vision_wasm_nosimd_internal.js",
    ),
    (
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_nosimd_internal.wasm",
        WASM_DIR / "vision_wasm_nosimd_internal.wasm",
    ),
    (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        MP_DIR / "pose_landmarker_heavy.task",
    ),
    (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MP_DIR / "hand_landmarker.task",
    ),
]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] Da ton tai: {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size // 1024} KB)")
        return
    print(f"[GET ] {url} -> {dest.relative_to(REPO_ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[OK  ] Da luu {len(data) // 1024} KB")


def main() -> int:
    print("=== Cai dat MediaPipe Offline cho Auto Fusion va VRM finger tracking ===")
    ok_count = 0
    for url, dest in FILES_TO_DOWNLOAD:
        try:
            download_file(url, dest)
            ok_count += 1
        except Exception as exc:
            print(f"[FAIL] Khong tai duoc {dest.name}: {exc}", file=sys.stderr)
            return 1
    print(f"\n[DONE] Da san sang {ok_count}/{len(FILES_TO_DOWNLOAD)} tep trong vendor/mediapipe/.")
    print("Khoi dong lai START_STUDIO.bat de bat dau dung MediaPipe Offline va theo doi ngon tay VRM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
