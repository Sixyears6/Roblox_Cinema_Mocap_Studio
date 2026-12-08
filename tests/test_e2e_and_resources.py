import base64
import ctypes
import importlib.util
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from ctypes import wintypes
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend import server

EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _get_process_memory_bytes():
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    hproc = kernel32.GetCurrentProcess()
    get_pmi = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if get_pmi is None:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_pmi = psapi.GetProcessMemoryInfo
    get_pmi.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    get_pmi.restype = wintypes.BOOL
    ok = get_pmi(hproc, ctypes.byref(pmc), pmc.cb)
    if not ok:
        err = ctypes.get_last_error()
        raise OSError(f"GetProcessMemoryInfo failed (winerr={err})")
    return int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)


def _get_system_memory_bytes():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    ok = kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    if not ok:
        err = ctypes.get_last_error()
        raise OSError(f"GlobalMemoryStatusEx failed (winerr={err})")
    used = int(ms.ullTotalPhys - ms.ullAvailPhys)
    return used, int(ms.ullTotalPhys)


def _query_gpu_vram_mib():
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if cp.returncode != 0 or not cp.stdout.strip():
            return None, None
        first_line = cp.stdout.strip().splitlines()[0]
        used_s, total_s = [x.strip() for x in first_line.split(",")[:2]]
        return int(used_s), int(total_s)
    except Exception:
        return None, None


class _MinimalCDPClient:
    """Minimal pure-stdlib WebSocket client for Edge CDP verification."""

    def __init__(self, ws_url: str):
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        self.sock = socket.create_connection((host, port), timeout=10.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake failed")
            buf += chunk
        if b"101" not in buf.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"Unexpected WebSocket status: {buf[:120]!r}")
        self.extra = buf.split(b"\r\n\r\n", 1)[1]
        self._msg_id = 0
        self.events = []

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self.extra:
            take = min(n, len(self.extra))
            out.extend(self.extra[:take])
            self.extra = self.extra[take:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise EOFError("WebSocket closed")
            out.extend(chunk)
        return bytes(out)

    def _recv_frame(self):
        b1, b2 = self._recv_exact(2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask_key = self._recv_exact(4) if masked else None
        payload = bytearray(self._recv_exact(length))
        if masked and mask_key:
            for i in range(len(payload)):
                payload[i] ^= mask_key[i % 4]
        if opcode == 0x8:
            raise EOFError("WebSocket close frame")
        if opcode == 0x9:
            self._send_raw(0xA, bytes(payload))
            return self._recv_frame()
        return payload.decode("utf-8", errors="replace")

    def _send_raw(self, opcode: int, data: bytes):
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked_data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked_data)

    def call(self, method: str, params: dict | None = None):
        self._msg_id += 1
        mid = self._msg_id
        msg = json.dumps({"id": mid, "method": method, "params": params or {}})
        self._send_raw(0x1, msg.encode("utf-8"))
        while True:
            txt = self._recv_frame()
            obj = json.loads(txt)
            if obj.get("id") == mid:
                if "error" in obj:
                    raise RuntimeError(f"CDP error on {method}: {obj['error']}")
                return obj.get("result", {})
            if "method" in obj:
                self.events.append(obj)

    def pump_events(self, duration: float = 1.0):
        end = time.time() + duration
        self.sock.settimeout(0.2)
        while time.time() < end:
            try:
                txt = self._recv_frame()
                obj = json.loads(txt)
                if "method" in obj:
                    self.events.append(obj)
            except socket.timeout:
                continue
            except Exception:
                break
        self.sock.settimeout(10.0)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def _make_synthetic_person_clip(video_path: Path, n_frames: int = 36, w: int = 640, h: int = 360):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(video_path), fourcc, 24.0, (w, h))
    if not vw.isOpened():
        raise RuntimeError("Could not open VideoWriter for synthetic clip")
    try:
        for i in range(n_frames):
            img = np.full((h, w, 3), 40, dtype=np.uint8)
            cx = w // 2 + int(20 * np.sin(i * 0.2))

            cv2.circle(img, (cx, 75), 22, (220, 200, 185), -1)
            cv2.rectangle(img, (cx - 32, 100), (cx + 32, 200), (80, 140, 220), -1)
            arm_y = int(125 - 45 * np.sin(i * 0.25))
            cv2.line(img, (cx - 34, 110), (cx - 75, arm_y), (220, 200, 185), 14)
            cv2.line(img, (cx + 34, 110), (cx + 75, arm_y), (220, 200, 185), 14)
            cv2.line(img, (cx - 16, 200), (cx - 22, 315), (70, 90, 160), 18)
            cv2.line(img, (cx + 16, 200), (cx + 22, 315), (70, 90, 160), 18)
            vw.write(img)
    finally:
        vw.release()


class TestE2EAndResources(unittest.TestCase):
    def test_ac6_frontend_http_and_headless_edge_runtime(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.MocapBridgeHandler)
        http_port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()

        try:

            for rel in ("/index.html", "/app.js", "/solvers/rig_solver.js", "/rig_config.json", "/vendor/three/build/three.module.js"):
                url = f"http://127.0.0.1:{http_port}{rel}"
                with urllib.request.urlopen(url, timeout=5) as resp:
                    self.assertEqual(resp.status, 200, f"GET {rel} returned {resp.status}")
                    body = resp.read().decode("utf-8", errors="replace")
                    self.assertGreater(len(body), 100)

            if not EDGE_EXE.is_file():
                self.skipTest(f"Edge not found at {EDGE_EXE}")

            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                cdp_port = s.getsockname()[1]

            # Edge headless có thể còn giữ file cache trong profile tạm lúc xóa (WinError 32): bỏ qua lỗi dọn dẹp, không bỏ qua kiểm tra.
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                proc = subprocess.Popen(
                    [
                        str(EDGE_EXE),
                        "--headless=new",
                        "--no-first-run",
                        "--disable-gpu-sandbox",
                        "--autoplay-policy=no-user-gesture-required",
                        f"--remote-debugging-port={cdp_port}",
                        f"--user-data-dir={td}",
                        "about:blank",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                client = None
                try:
                    ws_url = None
                    for _ in range(40):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as r:
                                targets = json.loads(r.read())
                                page = next((x for x in targets if x.get("type") == "page" and x.get("webSocketDebuggerUrl")), None)
                                if page:
                                    ws_url = page["webSocketDebuggerUrl"]
                                    break
                        except Exception:
                            time.sleep(0.2)
                    self.assertIsNotNone(ws_url, "Failed to connect to headless Edge CDP")

                    client = _MinimalCDPClient(ws_url)
                    client.call("Runtime.enable")
                    client.call("Page.enable")
                    client.call("Log.enable")
                    client.call("Page.navigate", {"url": f"http://127.0.0.1:{http_port}/index.html"})
                    client.pump_events(2.5)


                    eval_res = client.call(
                        "Runtime.evaluate",
                        {
                            "returnByValue": True,
                            "awaitPromise": True,
                            "expression": """(async () => {
                                const opts = Array.from(document.querySelectorAll('#kfJointSel option')).map(o => o.value);
                                const canvas = document.querySelector('canvas');
                                const mod = await import('/solvers/rig_solver.js');
                                const THREE = await import('/vendor/three/build/three.module.js');
                                const actor = mod.createSkeletonHierarchy ? mod.createSkeletonHierarchy(THREE, 0) : null;
                                const wlm = Array.from({length: 33}, () => ({x:0, y:0, z:0, visibility:0.9}));
                                wlm[11] = {x:0.2, y:-0.5, z:0, visibility:0.95};
                                wlm[12] = {x:-0.2, y:-0.5, z:0, visibility:0.95};
                                wlm[13] = {x:0.2, y:-0.8, z:-0.05, visibility:0.95};
                                wlm[15] = {x:0.2, y:-1.05, z:-0.08, visibility:0.95};
                                wlm[23] = {x:0.11, y:0, z:0, visibility:0.95};
                                wlm[24] = {x:-0.11, y:0, z:0, visibility:0.95};
                                const l2d = wlm.map(p => ({x: 0.5 + p.x * 0.3, y: 0.5 + p.y * 0.3, z: p.z, visibility: p.visibility}));
                                if (actor) mod.solveSingleActorPose(actor, wlm, l2d, { alpha: 1.0, snapInstant: true, activeZScale: 1.0 });
                                return {
                                    readyState: document.readyState,
                                    hasCanvas: Boolean(canvas),
                                    optCount: opts.length,
                                    opts,
                                    solvedLUA: actor ? actor.quats.leftUpperArm.toArray() : null,
                                };
                            })()""",
                        },
                    )
                    val = eval_res.get("result", {}).get("value") or {}
                    self.assertTrue(val.get("hasCanvas"), "3D WebGL canvas did not mount")
                    opts = set(val.get("opts") or [])
                    for required_opt in ("midTorso", "neck", "leftClavicle", "rightClavicle", "leftHand", "rightHand", "leftFoot", "rightFoot"):
                        self.assertIn(required_opt, opts, f"#kfJointSel missing option '{required_opt}'")


                    exceptions = [e for e in client.events if e.get("method") == "Runtime.exceptionThrown"]
                    console_errors = [
                        e for e in client.events
                        if e.get("method") == "Runtime.consoleAPICalled"
                        and (e.get("params") or {}).get("type") == "error"
                    ]
                    self.assertEqual(len(exceptions), 0, f"Uncaught JS exceptions in Edge: {exceptions}")
                    self.assertEqual(len(console_errors), 0, f"Console errors in Edge: {console_errors}")
                finally:
                    if client:
                        client.close()
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
        finally:
            httpd.shutdown()
            httpd.server_close()

    # Chạy pipeline RTMW3D thật: cần rtmlib (và model ONNX tải lần đầu). Máy/CI không có rtmlib thì bỏ qua có lý do,
    # thay vì báo lỗi ModuleNotFoundError như một lỗi code.
    @unittest.skipUnless(
        importlib.util.find_spec("rtmlib") is not None,
        "rtmlib not installed: AC7 runs the real RTMW3D pipeline (pip install rtmlib + model download); run it on the studio machine",
    )
    def test_ac7_pipeline_vram_and_ram_resource_bounds(self):
        vram_before, vram_total = _query_gpu_vram_mib()
        if vram_total is not None:
            self.assertLessEqual(vram_total, 4096 + 64)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            clip_path = td_path / "synthetic_36f.mp4"
            _make_synthetic_person_clip(clip_path, n_frames=36, w=640, h=360)
            raw_bytes = clip_path.read_bytes()

            orig_mem = server.RSI_MEMORY_FILE
            orig_dir = server.AI_MEM_DIR
            server.RSI_MEMORY_FILE = td_path / "rsi_memory.json"
            server.AI_MEM_DIR = td_path

            peak_vram = [vram_before or 0]
            stop_mon = threading.Event()

            def _vram_monitor():
                while not stop_mon.is_set():
                    used, _ = _query_gpu_vram_mib()
                    if used is not None and used > peak_vram[0]:
                        peak_vram[0] = used
                    time.sleep(0.25)

            mon_thread = threading.Thread(target=_vram_monitor, daemon=True)
            mon_thread.start()
            try:
                res = server.analyze_media_bytes(
                    "synthetic_36f.mp4",
                    raw_bytes,
                    max_actors=2,
                    target_fps=24.0,
                    max_frames=36,
                    use_rsi=True,
                    use_depth=True,
                )
            finally:
                stop_mon.set()
                mon_thread.join(timeout=2)
                server.RSI_MEMORY_FILE = orig_mem
                server.AI_MEM_DIR = orig_dir

            self.assertTrue(res.get("ok"))
            self.assertEqual(res.get("total_frames"), 36)

            rss_bytes, peak_rss_bytes = _get_process_memory_bytes()
            sys_used_bytes, sys_total_bytes = _get_system_memory_bytes()

            rss_gib = peak_rss_bytes / (1024.0 ** 3)
            cur_rss_gib = rss_bytes / (1024.0 ** 3)
            sys_used_gib = sys_used_bytes / (1024.0 ** 3)
            sys_total_gib = sys_total_bytes / (1024.0 ** 3)
            print(
                f"[AC7 METRICS] peakVRAM={peak_vram[0]}MiB/{vram_total}MiB "
                f"curRSS={cur_rss_gib:.3f}GiB peakRSS={rss_gib:.3f}GiB "
                f"sysUsed={sys_used_gib:.2f}GiB/{sys_total_gib:.2f}GiB",
                flush=True,
            )

            self.assertLess(rss_gib, 2.5, f"Python peak RSS {rss_gib:.2f} GiB exceeded 2.5 GiB target")
            self.assertLess(sys_used_gib, 16.0, f"System RAM used {sys_used_gib:.2f} GiB exceeded 16 GiB")
            if vram_total is not None:
                self.assertLessEqual(
                    peak_vram[0],
                    4096,
                    f"Peak GPU VRAM {peak_vram[0]} MiB exceeded 4096 MiB RTX 3050 bound",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
