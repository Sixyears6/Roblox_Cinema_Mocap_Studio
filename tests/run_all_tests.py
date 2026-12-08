import subprocess
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent


def _run_suite(name: str, cmd: list[str], ac_label: str) -> dict:
    print(f"\n{'=' * 72}")
    print(f"[RUN] {name} ({ac_label})")
    print(f"      CMD: {' '.join(cmd)}")
    print("=" * 72)
    t0 = time.time()
    cp = subprocess.run(cmd, cwd=str(ROOT_DIR))
    dt = round(time.time() - t0, 2)
    passed = cp.returncode == 0
    status = "PASS" if passed else f"FAIL (rc={cp.returncode})"
    print(f"[{status}] {name} finished in {dt:.2f}s")
    return {
        "name": name,
        "ac": ac_label,
        "passed": passed,
        "returncode": cp.returncode,
        "elapsed_sec": dt,
    }


def main() -> int:
    py = sys.executable
    suites = [
        (
            "Code Hygiene & Architecture Guardrails",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_code_hygiene.py")],
            "Hygiene",
        ),
        (
            "Frontend Rig & Retargeting (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_frontend_rig.mjs")],
            "AC1, AC2, AC5",
        ),
        (
            "Phase 1: Mocap v2 Schema, Multi-Actor Tracker, SMPL Engine & GPU Lock (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_phase1_mocap_v2.py")],
            "Phase 1",
        ),
        (
            "Backend AI Pipeline (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_backend_ai.py")],
            "AC6 Backend",
        ),
        (
            "Motion Filters, Foot-Lock IK & SMPL-R15 Retargeting (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_motion_filters.py")],
            "Phase 2 & 3",
        ),
        (
            "Blender 5.3 Compatibility & .blend Integrity (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_blender_compat.py")],
            "AC3, AC4",
        ),
        (
            "E2E Studio Browser & Hardware Resource Bounds (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_e2e_and_resources.py")],
            "AC6 E2E, AC7",
        ),
        (
            "Challenger Regressions — Frontend/Export (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_challenger_regressions.mjs")],
            "Regressions AC1-AC5",
        ),
        (
            "Self-Collision Solver: NaN rollback, malformed inputs, multi-actor (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_self_collision_solver.mjs")],
            "Hotfix A",
        ),
        (
            "R15 Anatomy Fix (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_r15_anatomy_fix.mjs")],
            "Anatomy",
        ),
        (
            "Manual QA Flags (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_manual_qa_flags.mjs")],
            "Manual QA",
        ),
        (
            "MediaPipe Local Engine Selection & Init Diagnostics (Node.js ESM)",
            ["node", "--test", str(TESTS_DIR / "test_mediapipe_engine.mjs")],
            "Hotfix E",
        ),
        (
            "Static MIME for MediaPipe module/WASM/model (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_static_mime.py")],
            "Hotfix E3",
        ),
        (
            "Challenger Regressions — Backend/Blender (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_challenger_regressions.py")],
            "Regressions AC3-AC6",
        ),
        (
            "Vision Preprocessing & Re-ID Tracking Hotfixes A1-A6 (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_vision_preprocessing_fixes.py")],
            "A1-A6",
        ),
        (
            "Master Sprint: Offline Guardrails, 3-Engine Auto Fusion & OpenRig QA (unittest)",
            [py, "-m", "unittest", "-v", str(TESTS_DIR / "test_phase7_8_qa.py")],
            "Master Sprint",
        ),
    ]

    results = [_run_suite(name, cmd, ac) for name, cmd, ac in suites]

    print(f"\n{'=' * 72}")
    print("ROBLOX CINEMA MOCAP STUDIO — TEST SUITE SUMMARY")
    print("=" * 72)
    all_ok = True
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            all_ok = False
        print(f"  [{tag:4s}] {r['name']} ({r['ac']}) — {r['elapsed_sec']:.2f}s")
    print("=" * 72)
    print(f"OVERALL: {'ALL SUITES PASSED' if all_ok else 'SOME SUITES FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
