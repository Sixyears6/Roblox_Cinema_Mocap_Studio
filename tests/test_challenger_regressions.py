import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.vision import depth_curriculum
from backend.vision import depth_fusion
from backend.motion import rsi_engine
from backend import server

BLEND_PATH = ROOT_DIR / "assets" / "mrxeno_r15_rig" / "MrXen0_R15RIG_v1.2.blend"


def _euler_xyz_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx_m @ ry_m @ rz_m


def _mat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [round(float(v), 6) for v in q]


def _make_spread_frame(z_val: float = 0.0):
    wlm = [{"x": 0.0, "y": 0.0, "z": z_val, "visibility": 0.9} for _ in range(33)]
    l2d = [{"x": 0.5, "y": 0.5, "z": z_val, "visibility": 0.9} for _ in range(33)]
    pts = {
        11: (0.40, 0.30), 12: (0.60, 0.30),
        13: (0.35, 0.45), 14: (0.65, 0.45),
        15: (0.35, 0.60), 16: (0.65, 0.60),
        23: (0.42, 0.55), 24: (0.58, 0.55),
        25: (0.42, 0.75), 26: (0.58, 0.75),
        27: (0.42, 0.90), 28: (0.58, 0.90),
    }
    for idx, (px, py) in pts.items():
        l2d[idx]["x"], l2d[idx]["y"] = px, py
        wlm[idx]["x"], wlm[idx]["y"] = px - 0.5, py - 0.5
    return wlm, l2d


class TestChallengerRegressions(unittest.TestCase):
    def test_depth_curriculum_rejects_nan_and_inf_stats_without_poisoning_memory(self):
        bad_cases = [
            {"samples": 25, "depth_corr": float("nan"), "sign_stability": 0.9, "est_depth_gain": 0.9},
            {"samples": 25, "depth_corr": 0.8, "sign_stability": float("nan"), "est_depth_gain": 0.9},
            {"samples": 25, "depth_corr": 0.8, "sign_stability": 0.9, "est_depth_gain": float("nan"), "bone_cv": 0.05},
            {"samples": 25, "depth_corr": 0.8, "sign_stability": 0.9, "est_depth_gain": 0.9, "bone_cv": float("nan")},
            {"samples": 25, "depth_corr": 0.8, "sign_stability": 0.9, "est_depth_gain": 0.9, "est_arm_z_scale": float("nan")},
        ]
        for bad_stats in bad_cases:
            mem = {}
            res = depth_curriculum.absorb_depth_clip(mem, bad_stats, {"style": "REAL_LIFE"})
            self.assertEqual(res["verdict"], "rejected", f"NaN stats must be rejected, got {res} for {bad_stats}")
            for k in ("depth_gain", "arm_z_scale", "leg_z_scale", "confidence"):
                self.assertTrue(math.isfinite(res[k]), f"Non-finite {k}={res[k]} for {bad_stats}")

            json.dumps(mem, allow_nan=False)

    def test_depth_fusion_handles_nan_dmap_and_nan_input_z_finitely(self):
        for label, dmap_fn, z_init in [
            ("nan_dmap", lambda _b: np.full((64, 64), np.nan, dtype=np.float32), 0.0),
            ("nan_wlm_z", lambda _b: np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64), float("nan")),
        ]:
            eng = depth_fusion.DepthAnythingV2Engine(Path("nonexistent.onnx"), use_dml=False, crop_depth=True)
            eng.ready = True
            eng.infer_depth_map = dmap_fn
            frames = []
            bgrs = []
            for i in range(4):
                wlm, l2d = _make_spread_frame(z_init)
                frames.append({"t": i * 0.05, "cut": i == 0, "worldLandmarks": [wlm], "landmarks": [l2d]})
                bgrs.append(np.zeros((120, 160, 3), dtype=np.uint8))

            out = eng.fuse_sequence_depth(frames, bgrs, max_actors=1, learned_depth_cfg={})
            for fi, fr in enumerate(out):
                for j, pt in enumerate(fr["worldLandmarks"][0]):
                    self.assertTrue(
                        math.isfinite(pt["z"]),
                        f"[{label}] frame {fi} joint {j} emitted non-finite z={pt['z']}",
                    )
            for sk, sv in (eng.last_depth_stats or {}).items():
                if isinstance(sv, float):
                    self.assertTrue(math.isfinite(sv), f"[{label}] non-finite stat {sk}={sv}")

    def test_rsi_corrupt_memory_and_nan_rig_signals(self):
        w_nan = [{"x": float("nan"), "y": float("inf"), "z": float("-inf"), "visibility": float("nan")} for _ in range(33)]
        l_nan = [{"x": float("nan"), "y": 0.5, "z": 0.0, "visibility": 0.95} for _ in range(33)]
        res_sig = rsi_engine.build_rig_signals_sequence(
            [{"t": 0.0, "worldLandmarks": [w_nan], "landmarks": [l_nan]}],
            cfg={"z_scale": float("nan"), "spine_flex_budget": float("nan")},
        )
        rs = res_sig[0]["rigSignals"][0]
        for grp, keys in (
            ("spine3", ("pelvisUp", "midUp", "chestUp", "pelvisLeft", "chestLeft")),
            ("neckHead", ("neckUp", "headForward", "headLeft")),
            ("poles", ("armL", "armR", "legL", "legR")),
        ):
            for k in keys:
                self.assertTrue(all(math.isfinite(c) for c in rs[grp][k]), f"Non-finite {grp}.{k}")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mem_path = td_p / "rsi_memory.json"
            mem_path.write_text("{corrupt json", encoding="utf-8")
            mem = rsi_engine.load_rsi_memory(mem_path)
            self.assertIsInstance(mem, dict)
            self.assertIn("profiles", mem)

    def test_blender_world_rotation_differential_equivalence(self):
        blender_exe = server.find_blender()
        if not blender_exe or not blender_exe.is_file():
            self.skipTest("Blender executable not available")

        eulers = {
            "lt": (0.28, 0.65, -0.18), "mt": (-0.22, 0.38, 0.14), "ut": (0.18, -0.32, -0.09),
            "nk": (0.14, 0.24, 0.05), "hd": (-0.19, 0.45, -0.11),
            "lc": (0.06, 0.18, 0.28), "lua": (-1.15, 0.35, 0.42), "lla": (-0.85, 0.22, 0.04), "lh": (0.28, -0.35, 0.18),
            "rc": (-0.05, -0.18, -0.24), "rua": (-0.75, -0.28, -0.38), "rla": (-1.05, -0.14, 0.03), "rh": (-0.22, 0.28, -0.14),
            "lul": (-0.55, 0.18, 0.14), "lll": (1.05, 0.04, -0.04), "lf": (-0.28, 0.09, 0.07),
            "rul": (0.38, -0.14, -0.09), "rll": (0.68, -0.05, 0.03), "rf": (0.24, -0.08, -0.05),
        }
        mats = {k: _euler_xyz_to_mat(*v) for k, v in eulers.items()}
        q_map = {k: _mat_to_quat_xyzw(m) for k, m in mats.items()}
        payload = {
            "scene": "blender_diff_regression",
            "maxActors": 1,
            "isShorts": False,
            "frames": [{"frame": 1, "t": 0.0, "actors": [{"id": 0, "root": [0.15, -0.05, 0.25], "clavLocL": [0.02, 0.03, 0.015], "clavLocR": [-0.025, 0.015, -0.01], "q": q_map}]}],
        }
        config = {
            "useAutoCam": False, "assetPath": str(BLEND_PATH), "assetExt": ".blend",
            "sceneSet": None, "playFps": 24, "moodHex": {"sky": "#1A1917", "floor": "#22201D", "key": "#FFF7EB"},
        }
        js_code = (
            "import { generateBlenderPythonScriptFromPayload } from './frontend/solvers/rig_solver.js';\n"
            "process.stdout.write(generateBlenderPythonScriptFromPayload(JSON.parse(process.argv[1]), JSON.parse(process.argv[2])));\n"
        )
        script = subprocess.run(
            ["node", "--input-type=module", "-e", js_code, json.dumps(payload), json.dumps(config)],
            cwd=str(ROOT_DIR), capture_output=True, text=True, check=True,
        ).stdout

        deform_bones = [
            "LowerTorso", "UpperTorso", "Head",
            "LeftUpperArm", "LeftLowerArm", "LeftHand",
            "RightUpperArm", "RightLowerArm", "RightHand",
            "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
            "RightUpperLeg", "RightLowerLeg", "RightFoot",
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gen_py = td_p / "gen.py"
            gen_py.write_text(script, encoding="utf-8")
            out_json = td_p / "rep.json"
            probe_py = td_p / "probe.py"
            probe_py.write_text(
                f"""import bpy, json
from pathlib import Path
bpy.ops.wm.open_mainfile(filepath=r"{BLEND_PATH}")
arm0 = bpy.data.objects.get("Roblox_R15")
bpy.context.view_layer.update()
rest_mats = {{b: [[float(v) for v in row] for row in (arm0.matrix_world @ arm0.pose.bones[b].matrix).to_3x3()] for b in {deform_bones!r}}}
exec(compile(Path(r"{gen_py}").read_text(encoding="utf-8"), str(r"{gen_py}"), "exec"), {{"__name__": "__main__"}})
arm = bpy.data.objects.get("Roblox_R15")
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
arm_eval = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
posed_mats = {{b: [[float(v) for v in row] for row in (arm_eval.matrix_world @ arm_eval.pose.bones[b].matrix).to_3x3()] for b in {deform_bones!r}}}
Path(r"{out_json}").write_text(json.dumps({{"rest": rest_mats, "posed": posed_mats}}), encoding="utf-8")
""",
                encoding="utf-8",
            )
            cp_b = subprocess.run([str(blender_exe), "-b", "--python", str(probe_py)], capture_output=True, text=True, timeout=120)
            self.assertEqual(cp_b.returncode, 0, cp_b.stderr)
            rep = json.loads(out_json.read_text(encoding="utf-8"))

        r_up_w = mats["lt"] @ mats["mt"] @ mats["ut"]
        three_world = {
            "LowerTorso": mats["lt"], "UpperTorso": r_up_w, "Head": r_up_w @ mats["nk"] @ mats["hd"],
            "LeftUpperArm": r_up_w @ mats["lc"] @ mats["lua"],
            "LeftLowerArm": r_up_w @ mats["lc"] @ mats["lua"] @ mats["lla"],
            "LeftHand": r_up_w @ mats["lc"] @ mats["lua"] @ mats["lla"] @ mats["lh"],
            "RightUpperArm": r_up_w @ mats["rc"] @ mats["rua"],
            "RightLowerArm": r_up_w @ mats["rc"] @ mats["rua"] @ mats["rla"],
            "RightHand": r_up_w @ mats["rc"] @ mats["rua"] @ mats["rla"] @ mats["rh"],
            "LeftUpperLeg": mats["lt"] @ mats["lul"],
            "LeftLowerLeg": mats["lt"] @ mats["lul"] @ mats["lll"],
            "LeftFoot": mats["lt"] @ mats["lul"] @ mats["lll"] @ mats["lf"],
            "RightUpperLeg": mats["lt"] @ mats["rul"],
            "RightLowerLeg": mats["lt"] @ mats["rul"] @ mats["rll"],
            "RightFoot": mats["lt"] @ mats["rul"] @ mats["rll"] @ mats["rf"],
        }
        p_mat = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        for bname in deform_bones:
            r_delta_actual = np.array(rep["posed"][bname]) @ np.array(rep["rest"][bname]).T
            r_delta_expected = p_mat @ three_world[bname] @ p_mat.T
            cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(r_delta_actual @ r_delta_expected.T)) - 1.0)))
            err_deg = math.degrees(math.acos(cos_ang))
            self.assertLess(err_deg, 1.0, f"Blender deform bone {bname} world rotation error {err_deg:.4f} deg >= 1.0 deg")


if __name__ == "__main__":
    unittest.main(verbosity=2)
