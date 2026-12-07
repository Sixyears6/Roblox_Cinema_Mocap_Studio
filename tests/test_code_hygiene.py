import json
import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "vendor", "tests", "node_modules", "__pycache__", "assets", "workspace_data", ".venv", "venv"}

LEGACY_BASELINES = {
    "frontend/app.js": 3869,
    "backend/server.py": 1887,
    "frontend/solvers/rig_solver.js": 1430,
    "backend/motion/rsi_engine.py": 1135,
    "backend/motion/motion_filters.py": 1107,
    "backend/motion/smpl_loader.py": 1037,
    "backend/vision/depth_fusion.py": 682,
    "frontend/solvers/studio_bridge.js": 784,
    "backend/motion/mocap_schema.py": 616,
    "frontend/exporters/exporters.js": 604,
}
LEGACY_MAX_GROWTH = 25
NON_LEGACY_MAX_LINES = 600


class TestCodeHygiene(unittest.TestCase):
    def test_file_line_limits(self):
        violations = []
        for dirpath, dirnames, filenames in os.walk(ROOT_DIR):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fname in filenames:
                p = Path(dirpath) / fname
                if p.suffix.lower() not in (".py", ".js", ".mjs"):
                    continue
                rel = p.relative_to(ROOT_DIR).as_posix()
                line_count = len(p.read_text(encoding="utf-8").splitlines())
                if rel in LEGACY_BASELINES:
                    cap = LEGACY_BASELINES[rel] + LEGACY_MAX_GROWTH
                    if line_count > cap:
                        violations.append(f"{rel}: {line_count} lines > legacy cap {cap} (baseline {LEGACY_BASELINES[rel]})")
                else:
                    if line_count > NON_LEGACY_MAX_LINES:
                        violations.append(f"{rel}: {line_count} lines > {NON_LEGACY_MAX_LINES} limit")
        self.assertEqual(violations, [], f"Line limit violations:\n" + "\n".join(violations))

    def test_no_static_kalidokit_import(self):
        static_re = re.compile(r"""^\s*import\s+[^;]*?from\s+['"]\./kalidokit_r15\.js['"]""", re.MULTILINE)
        for rel in ("frontend/solvers/studio_bridge.js", "frontend/app.js"):
            p = ROOT_DIR / rel
            if not p.exists():
                continue
            text = p.read_text(encoding="utf-8")
            self.assertIsNone(
                static_re.search(text),
                f"{rel} must use dynamic import() for ./kalidokit_r15.js, not static import",
            )

    def test_full_repo_code_not_tracked_by_git(self):
        cp = subprocess.run(
            ["git", "ls-files", "full_repo_code.txt"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(cp.stdout.strip(), "", "full_repo_code.txt must not be tracked by git")

    def test_rig_config_valid_json_and_19_joints(self):
        cfg_path = ROOT_DIR / "rig_config.json"
        self.assertTrue(cfg_path.exists(), "rig_config.json is missing")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        compact_map = data.get("COMPACT_KEY_MAP")
        self.assertIsInstance(compact_map, dict, "COMPACT_KEY_MAP must be a dict")
        self.assertEqual(len(compact_map), 19, f"Expected 19 joints in COMPACT_KEY_MAP, got {len(compact_map)}")


if __name__ == "__main__":
    unittest.main()
