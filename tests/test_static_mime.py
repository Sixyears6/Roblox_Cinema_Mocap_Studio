"""Phần E3 (hotfix): server phải trả đúng MIME cho file MediaPipe, không phụ thuộc mimetypes/registry của máy.

Trên Windows, registry có thể map .mjs -> text/plain; trình duyệt khi đó từ chối import() module MediaPipe
và MediaPipe Local không bao giờ khởi tạo được.
"""
import mimetypes
import unittest
from unittest import mock

from backend import server


class TestStaticMime(unittest.TestCase):
    def _guess(self, path):
        handler = server.MocapBridgeHandler.__new__(server.MocapBridgeHandler)
        return handler.guess_type(path)

    def test_mediapipe_and_module_types(self):
        expected = {
            "/vendor/mediapipe/vision_bundle.mjs": "text/javascript",
            "/vendor/mediapipe/wasm/vision_wasm_internal.js": "text/javascript",
            "/vendor/mediapipe/wasm/vision_wasm_internal.wasm": "application/wasm",
            "/vendor/mediapipe/pose_landmarker_heavy.task": "application/octet-stream",
            "/app.js": "text/javascript",
        }
        for path, ctype in expected.items():
            self.assertEqual(self._guess(path), ctype, path)

    def test_registry_override_does_not_break_mjs(self):
        # Giả lập registry Windows trả text/plain cho .mjs: server vẫn phải trả text/javascript.
        with mock.patch.object(mimetypes, "guess_type", return_value=("text/plain", None)):
            self.assertEqual(self._guess("/vendor/mediapipe/vision_bundle.mjs"), "text/javascript")


if __name__ == "__main__":
    unittest.main()
