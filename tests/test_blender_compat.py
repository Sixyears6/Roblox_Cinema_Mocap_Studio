import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BLEND_PATH = ROOT_DIR / "assets" / "mrxeno_r15_rig" / "MrXen0_R15RIG_v1.2.blend"
EXPECTED_BLEND_SIZE = 3293489
EXPECTED_BLEND_SHA256 = "FDA43219A19211646B77BD18EDD716BA40311EEE572985454AC8BAB4B0AA554A"

REQUIRED_MRXENO_BONES = [
    "TORSO",
    "LowTorso",
    "UpTorso",
    "HEAD",
    "FK_UpperArm.L",
    "FK_LowerArm.L",
    "FK_Hand.L",
    "FK_UpperArm.R",
    "FK_LowerArm.R",
    "FK_Hand.R",
    "FK_UpperLeg.L",
    "FK_LowerLeg.L",
    "FK_Foot.L",
    "FK_UpperLeg.R",
    "FK_LowerLeg.R",
    "FK_Foot.R",
]

REQUIRED_DEFORM_TARGETS = [
    "LowerTorso",
    "UpperTorso",
    "Head",
    "LeftHand",
    "RightHand",
    "LeftFoot",
    "RightFoot",
]


def _build_rich_payload():
    def actor_pose(t_idx: int):
        if t_idx == 0:

            return {
                "id": 0,
                "root": [0.12, 0.04, -0.15],
                "clavLocL": [0.02, 0.03, 0.01],
                "clavLocR": [-0.02, 0.01, -0.01],
                "lt": [0.12, 0.25, -0.05],
                "mt": [0.18, 0.15, 0.04],
                "ut": [0.15, 0.20, -0.04],
                "nk": [0.10, 0.22, 0.02],
                "hd": [0.14, 0.28, -0.06],
                "lc": [0.02, 0.12, 0.26],
                "lua": [-1.25, 0.15, 0.45],
                "lla": [-0.95, 0.08, 0.05],
                "lh": [0.35, 0.18, -0.15],
                "rc": [-0.04, -0.10, -0.18],
                "rua": [-0.65, -0.12, -0.35],
                "rla": [-0.80, -0.05, 0.0],
                "rh": [-0.30, -0.15, 0.18],
                "lul": [-0.55, 0.08, 0.12],
                "lll": [0.95, 0.0, 0.0],
                "lf": [-0.32, 0.05, 0.04],
                "rul": [0.35, -0.06, -0.10],
                "rll": [0.65, 0.0, 0.0],
                "rf": [0.28, -0.04, -0.05],
                "q": {
                    "lt": [0.059, 0.124, -0.028, 0.9901],
                    "mt": [0.089, 0.075, 0.013, 0.9931],
                    "ut": [0.076, 0.098, -0.027, 0.9919],
                    "nk": [0.049, 0.110, 0.004, 0.9927],
                    "hd": [0.072, 0.138, -0.039, 0.9870],
                    "lc": [0.002, 0.061, 0.129, 0.9897],
                    "lua": [-0.558, 0.175, 0.149, 0.7973],
                    "lla": [-0.457, 0.046, 0.004, 0.8883],
                    "lh": [0.178, 0.075, -0.088, 0.9772],
                    "rc": [-0.015, -0.051, -0.089, 0.9946],
                    "rua": [-0.326, -0.001, -0.165, 0.9308],
                    "rla": [-0.389, -0.023, 0.010, 0.9209],
                    "rh": [-0.155, -0.059, 0.100, 0.9810],
                    "lul": [-0.270, 0.054, 0.048, 0.9602],
                    "lll": [0.457, 0.0, 0.0, 0.8893],
                    "lf": [-0.159, 0.028, 0.016, 0.9867],
                    "rul": [0.174, -0.021, -0.054, 0.9830],
                    "rll": [0.319, 0.0, 0.0, 0.9478],
                    "rf": [0.140, -0.016, -0.027, 0.9897],
                },
            }

        return {
            "id": 0,
            "root": [-0.08, 0.0, 0.10],
            "clavLocL": [0.0, 0.0, 0.0],
            "clavLocR": [0.0, 0.0, 0.0],
            "lt": [-0.10, -0.20, 0.05],
            "mt": [-0.12, -0.10, -0.03],
            "ut": [-0.10, -0.15, 0.04],
            "nk": [-0.08, -0.18, -0.02],
            "hd": [-0.10, -0.20, 0.04],
            "lc": [0.0, -0.05, 0.05],
            "lua": [0.25, -0.10, 0.15],
            "lla": [-0.30, 0.0, 0.0],
            "lh": [-0.20, -0.10, 0.10],
            "rc": [0.0, 0.08, -0.24],
            "rua": [-1.35, -0.10, -0.40],
            "rla": [-1.05, 0.0, 0.0],
            "rh": [0.28, 0.12, -0.12],
            "lul": [0.25, 0.0, 0.05],
            "lll": [0.35, 0.0, 0.0],
            "lf": [0.22, 0.0, 0.0],
            "rul": [-0.45, 0.0, -0.08],
            "rll": [1.10, 0.0, 0.0],
            "rf": [-0.30, 0.0, 0.0],
            "q": {
                "lt": [-0.051, -0.099, 0.020, 0.9936],
                "mt": [-0.061, -0.049, -0.018, 0.9968],
                "ut": [-0.051, -0.074, 0.016, 0.9958],
                "nk": [-0.041, -0.089, -0.014, 0.9951],
                "hd": [-0.052, -0.099, 0.015, 0.9936],
                "lc": [0.001, -0.025, 0.025, 0.9994],
                "lua": [0.128, -0.040, 0.081, 0.9876],
                "lla": [-0.149, 0.0, 0.0, 0.9888],
                "lh": [-0.102, -0.045, 0.045, 0.9928],
                "rc": [-0.005, 0.040, -0.120, 0.9920],
                "rua": [-0.594, -0.163, -0.130, 0.7771],
                "rla": [-0.501, 0.0, 0.0, 0.8653],
                "rh": [0.142, 0.051, -0.068, 0.9862],
                "lul": [0.125, -0.003, 0.025, 0.9918],
                "lll": [0.174, 0.0, 0.0, 0.9847],
                "lf": [0.110, 0.0, 0.0, 0.9940],
                "rul": [-0.223, 0.009, -0.039, 0.9740],
                "rll": [0.523, 0.0, 0.0, 0.8525],
                "rf": [-0.149, 0.0, 0.0, 0.9888],
            },
        }

    return {
        "scene": "blender_compat_test",
        "solver": "multi-actor-quaternion-v5",
        "maxActors": 1,
        "isShorts": False,
        "frames": [
            {"frame": 1, "t": 0.0, "actors": [actor_pose(0)]},
            {"frame": 2, "t": 1.0 / 24.0, "cut": True, "actors": [actor_pose(1)]},
        ],
    }


def _generate_blender_script(payload: dict) -> str:
    config = {
        "useAutoCam": False,
        "assetPath": str(BLEND_PATH),
        "assetExt": ".blend",
        "sceneSet": None,
        "playFps": 24,
        "moodHex": {"sky": "#1A1917", "floor": "#22201D", "key": "#FFF7EB"},
    }
    js_code = (
        "import { generateBlenderPythonScriptFromPayload } from './frontend/solvers/rig_solver.js';\n"
        "const payload = JSON.parse(process.argv[1]);\n"
        "const cfg = JSON.parse(process.argv[2]);\n"
        "process.stdout.write(generateBlenderPythonScriptFromPayload(payload, cfg));\n"
    )
    cp = subprocess.run(
        ["node", "--input-type=module", "-e", js_code, json.dumps(payload), json.dumps(config)],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return cp.stdout


def _build_isolated_joint_rotation_payload() -> tuple[dict, dict]:
    config = json.loads((ROOT_DIR / "rig_config.json").read_text(encoding="utf-8"))
    compact = config["COMPACT_KEY_MAP"]
    joint_keys = list(compact)
    axes = config["anatomicalLimits"]
    frames = []
    for frame_index in range(len(joint_keys) + 1):
        joint_key = joint_keys[frame_index - 1] if frame_index else None
        axis = axes[joint_key]["axis"] if joint_key else None
        if axis:
            length = math.sqrt(sum(value * value for value in axis))
            half_sin = math.sin(math.pi / 12)
            q = [value / length * half_sin for value in axis] + [math.cos(math.pi / 12)]
        else:
            q = [0.0, 0.0, 0.0, 1.0]
        quats = {
            short: (q if key == joint_key else [0.0, 0.0, 0.0, 1.0])
            for key, short in compact.items()
        }
        actor = {"id": 0, "root": [0.0, 0.0, 0.0], "q": quats}
        frames.append({"frame": frame_index + 1, "t": frame_index / 24, "actors": [actor]})

    blender_bones = {
        "lowerTorso": "TORSO",
        "midTorso": "TORSO",
        "upperTorso": "UpTorso",
        "neck": "HEAD",
        "head": "HEAD",
        "leftClavicle": "FK_UpperArm.L",
        "leftUpperArm": "FK_UpperArm.L",
        "leftLowerArm": "FK_LowerArm.L",
        "leftHand": "FK_Hand.L",
        "rightClavicle": "FK_UpperArm.R",
        "rightUpperArm": "FK_UpperArm.R",
        "rightLowerArm": "FK_LowerArm.R",
        "rightHand": "FK_Hand.R",
        "leftUpperLeg": "FK_UpperLeg.L",
        "leftLowerLeg": "FK_LowerLeg.L",
        "leftFoot": "FK_Foot.L",
        "rightUpperLeg": "FK_UpperLeg.R",
        "rightLowerLeg": "FK_LowerLeg.R",
        "rightFoot": "FK_Foot.R",
    }
    return {
        "scene": "isolated_joint_rotation_test",
        "solver": "multi-actor-quaternion-v5",
        "maxActors": 1,
        "frames": frames,
    }, blender_bones


def _three_world_rotations() -> dict:
    js_code = """
import * as THREE from './vendor/three/build/three.module.js';
import { createSkeletonHierarchy, JOINT_KEYS, RIG_CONFIG } from './frontend/solvers/rig_solver.js';
const actor = createSkeletonHierarchy();
const output = {};
for (const key of JOINT_KEYS) {
  const axis = new THREE.Vector3(...RIG_CONFIG.anatomicalLimits[key].axis).normalize();
  actor.rig[key].quaternion.setFromAxisAngle(axis, Math.PI / 6);
  actor.rig.root.updateMatrixWorld(true);
  const q = new THREE.Quaternion().setFromRotationMatrix(actor.rig[key].matrixWorld);
  output[key] = [q.x, q.y, q.z, q.w];
  actor.rig[key].quaternion.identity();
}
process.stdout.write(JSON.stringify(output));
"""
    cp = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(cp.stdout)


def _find_blender_exe():
    try:
        from backend import server
        b = server.find_blender()
        if b and b.is_file():
            return b
    except Exception:
        pass
    local_store = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WindowsApps" / "blender-launcher.exe"
    if local_store.is_file():
        return local_store
    w = shutil.which("blender")
    return Path(w) if w else None


class TestBlenderCompatibility(unittest.TestCase):
    def test_ac3_blend_asset_integrity(self):
        self.assertTrue(BLEND_PATH.is_file(), f"Missing .blend asset: {BLEND_PATH}")
        data = BLEND_PATH.read_bytes()
        self.assertEqual(len(data), EXPECTED_BLEND_SIZE, "MrXen0_R15RIG_v1.2.blend size changed")
        sha = hashlib.sha256(data).hexdigest().upper()
        self.assertEqual(sha, EXPECTED_BLEND_SHA256, "MrXen0_R15RIG_v1.2.blend SHA256 mismatch")

    def test_ac4_generated_script_syntax_and_bone_map(self):
        payload = _build_rich_payload()
        script = _generate_blender_script(payload)
        self.assertIsInstance(script, str)
        self.assertGreater(len(script), 1000)


        ast.parse(script)


        for bone in REQUIRED_MRXENO_BONES:
            self.assertIn(f'"{bone}"', script, f"Missing bone mapping '{bone}' in generated script")
        self.assertIn("ARM_IK_FK", script)
        self.assertIn("LEG_IK_FK", script)
        self.assertIn("MCH_SWITCH_", script)

    def test_ac4_headless_blender_execution(self):
        blender_exe = _find_blender_exe()
        if blender_exe is None:
            self.skipTest("Blender executable not found on this machine; mock test covers bpy API.")

        payload = _build_rich_payload()
        script = _generate_blender_script(payload)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gen_py = td_path / "generated_scene.py"
            gen_py.write_text(script, encoding="utf-8")
            report_json = td_path / "blender_report.json"

            verify_py = td_path / "verify_in_blender.py"
            verify_py.write_text(
                f"""import bpy, json
from pathlib import Path

report = {{"ok": False, "errors": []}}
try:
    src = Path(r"{gen_py}").read_text(encoding="utf-8")
    ns = {{"__name__": "__main__"}}
    exec(compile(src, str(r"{gen_py}"), "exec"), ns)

    arm = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if arm is None:
        raise RuntimeError("Roblox_R15 armature not found after running generated script")

    props = arm.pose.bones.get("PROPERTIES")
    if props is None:
        raise RuntimeError("PROPERTIES bone missing")

    ik_fk = {{
        pk: float(props[pk]) if pk in props.keys() else None
        for pk in ("ARM_IK_FK.L", "ARM_IK_FK.R", "LEG_IK_FK.L", "LEG_IK_FK.R")
    }}
    report["ik_fk"] = ik_fk

    act = arm.animation_data.action if arm.animation_data else None
    if act is None:
        raise RuntimeError("No Action assigned to Roblox_R15")

    def iter_fc(a):
        if hasattr(a, "fcurves") and len(a.fcurves) > 0:
            for fc in a.fcurves:
                yield fc
        elif hasattr(a, "layers"):
            for layer in a.layers:
                for strip in getattr(layer, "strips", []):
                    for cb in getattr(strip, "channelbags", []):
                        for fc in getattr(cb, "fcurves", []):
                            yield fc

    keyframed_bones = {{}}
    for fc in iter_fc(act):
        dp = getattr(fc, "data_path", "")
        if 'pose.bones["' in dp and "rotation_quaternion" in dp:
            bname = dp.split('pose.bones["', 1)[1].split('"]', 1)[0]
            vals = [kp.co.y for kp in fc.keyframe_points]
            keyframed_bones.setdefault(bname, []).extend(vals)
    report["keyframed_bone_counts"] = {{k: len(v) for k, v in keyframed_bones.items()}}

    scene = bpy.context.scene
    def capture_deform_state(frame_no):
        scene.frame_set(frame_no)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        arm_eval = arm.evaluated_get(deps)
        out = {{}}
        for bname in {REQUIRED_DEFORM_TARGETS!r}:
            pb = arm_eval.pose.bones.get(bname)
            if pb is None:
                out[bname] = None
            else:
                mat = arm_eval.matrix_world @ pb.matrix
                out[bname] = {{
                    "head": [round(float(x), 5) for x in mat.translation],
                    "quat": [round(float(x), 5) for x in mat.to_quaternion()],
                }}
        return out

    report["frame_1"] = capture_deform_state(1)
    report["frame_2"] = capture_deform_state(2)
    report["ok"] = True
except Exception as exc:
    import traceback
    report["errors"].append(traceback.format_exc())

Path(r"{report_json}").write_text(json.dumps(report, indent=2), encoding="utf-8")
""",
                encoding="utf-8",
            )

            cp = subprocess.run(
                [str(blender_exe), "-b", "--python", str(verify_py)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(cp.returncode, 0, f"Blender headless exited with {cp.returncode}: {cp.stderr}")
            self.assertTrue(report_json.is_file(), "Blender headless verification did not produce JSON report")
            report = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertTrue(report.get("ok"), f"Blender script runtime errors: {report.get('errors')}")


            for k in ("ARM_IK_FK.L", "ARM_IK_FK.R", "LEG_IK_FK.L", "LEG_IK_FK.R"):
                self.assertEqual(report["ik_fk"].get(k), 0.0, f"{k} expected 0.0, got {report['ik_fk'].get(k)}")


            kf_counts = report.get("keyframed_bone_counts", {})
            for bone in REQUIRED_MRXENO_BONES:
                self.assertGreaterEqual(
                    kf_counts.get(bone, 0),
                    4,
                    f"Mapped bone '{bone}' missing rotation_quaternion keyframes in Action ({kf_counts})",
                )


            f1 = report["frame_1"]
            f2 = report["frame_2"]
            for target in REQUIRED_DEFORM_TARGETS:
                self.assertIsNotNone(f1.get(target), f"Deform target '{target}' missing at frame 1")
                self.assertIsNotNone(f2.get(target), f"Deform target '{target}' missing at frame 2")
                pos_diff = sum((a - b) ** 2 for a, b in zip(f1[target]["head"], f2[target]["head"])) ** 0.5
                q_dot = abs(sum(a * b for a, b in zip(f1[target]["quat"], f2[target]["quat"])))
                self.assertTrue(
                    pos_diff > 0.02 or q_dot < 0.995,
                    f"Deform target '{target}' did not deform across frames (pos_diff={pos_diff:.4f}, q_dot={q_dot:.4f})",
                )

    def test_isolated_30deg_joint_world_rotation_deviations(self):
        blender_exe = _find_blender_exe()
        if blender_exe is None:
            self.skipTest("Blender executable not found; cannot measure per-joint world rotations.")

        payload, blender_bones = _build_isolated_joint_rotation_payload()
        script = _generate_blender_script(payload)
        expected = _three_world_rotations()

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gen_py = td_path / "generated_joint_rotations.py"
            gen_py.write_text(script, encoding="utf-8")
            report_json = td_path / "joint_rotation_report.json"
            verify_py = td_path / "verify_joint_rotations.py"
            verify_py.write_text(
                f"""import bpy, json, math
from pathlib import Path

report = {{"ok": False, "deviations": {{}}, "errors": []}}
try:
    src = Path(r"{gen_py}").read_text(encoding="utf-8")
    ns = {{"__name__": "__main__"}}
    exec(compile(src, str(r"{gen_py}"), "exec"), ns)
    scene = bpy.context.scene
    arm = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if arm is None:
        raise RuntimeError("Roblox_R15 armature missing after export")

    p = ns["P"]
    p_t = p.transposed()
    bone_map = {blender_bones!r}
    expected = {expected!r}
    scene.frame_set(1)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    arm_eval = arm.evaluated_get(deps)
    rest_world = {{}}
    for key, bone_name in bone_map.items():
        pb = arm_eval.pose.bones.get(bone_name)
        if pb is None:
            raise RuntimeError(f"Mapped Blender bone missing: {{bone_name}}")
        rest_world[key] = (arm_eval.matrix_world @ pb.matrix).to_quaternion()

    for frame_no, key in enumerate(bone_map, start=2):
        scene.frame_set(frame_no)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        arm_eval = arm.evaluated_get(deps)
        pb = arm_eval.pose.bones[bone_map[key]]
        posed_world = (arm_eval.matrix_world @ pb.matrix).to_quaternion()
        delta_blender = posed_world @ rest_world[key].inverted()
        delta_three = (p_t @ delta_blender.to_matrix() @ p).to_quaternion().normalized()
        exp = expected[key]
        dot = abs(delta_three.x * exp[0] + delta_three.y * exp[1] + delta_three.z * exp[2] + delta_three.w * exp[3])
        deviation = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))
        report["deviations"][key] = {{
            "bone": bone_map[key],
            "degrees": deviation,
            "blender_quat": [delta_three.x, delta_three.y, delta_three.z, delta_three.w],
            "three_quat": exp,
        }}
    report["ok"] = True
except Exception:
    import traceback
    report["errors"].append(traceback.format_exc())

Path(r"{report_json}").write_text(json.dumps(report, indent=2), encoding="utf-8")
""",
                encoding="utf-8",
            )
            cp = subprocess.run(
                [str(blender_exe), "-b", "--python", str(verify_py)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(cp.returncode, 0, f"Blender headless failed: {cp.stderr}")
            self.assertTrue(report_json.is_file(), "Blender did not write the joint comparison report")
            report = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertTrue(report.get("ok"), f"Blender joint comparison failed: {report.get('errors')}")
            self.assertEqual(set(report["deviations"]), set(expected))

            print("\nIsolated 30deg Blender vs Three.js world rotation deviations:")
            print("| JOINT_KEY | BLENDER BONE | DEVIATION |")
            print("|---|---|---:|")
            for key, result in report["deviations"].items():
                self.assertTrue(math.isfinite(result["degrees"]), f"Non-finite deviation for {key}")
                print(f"| {key} | {result['bone']} | {result['degrees']:.3f} deg |")

    def test_ac4_bpy_mock_fallback_check(self):
        """Lightweight bpy API mock verification for environments without Blender."""
        payload = _build_rich_payload()
        script = _generate_blender_script(payload)

        class _MockVec:
            def __init__(self, vals=(0.0, 0.0, 0.0)):
                self._v = list(vals)

            def __iter__(self):
                return iter(self._v)

            def __getitem__(self, idx):
                return self._v[idx]

            def __sub__(self, other):
                return _MockVec([a - b for a, b in zip(self._v, other._v)])

            def to_track_quat(self, *_args):
                return _MockQuat()

        class _MockQuat:
            def __init__(self, vals=(1.0, 0.0, 0.0, 0.0)):
                self._q = list(vals)

            def __iter__(self):
                return iter(self._q)

            def dot(self, other):
                return sum(a * b for a, b in zip(self._q, other._q))

            def negate(self):
                self._q = [-x for x in self._q]

            def copy(self):
                return _MockQuat(self._q)

            def inverted(self):
                return _MockQuat([self._q[0], -self._q[1], -self._q[2], -self._q[3]])

            def normalized(self):
                return _MockQuat(self._q)

            def __mul__(self, other):
                return _MockQuat(self._q)

            def __matmul__(self, other):
                return _MockQuat(self._q)

            def to_matrix(self):
                return _MockMat()

            def to_euler(self):
                return (0.0, 0.0, 0.0)

        class _MockMat:
            def __init__(self, rows=None):
                self.rows = rows or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

            def transposed(self):
                return _MockMat()

            def normalized(self):
                return self

            def to_3x3(self):
                return self

            def to_quaternion(self):
                return _MockQuat()

            def copy(self):
                return _MockMat()

            def __matmul__(self, other):
                if isinstance(other, _MockVec):
                    return _MockVec(other._v)
                return _MockMat()

        class _MockEuler:
            def __init__(self, *_args):
                pass

            def to_matrix(self):
                return _MockMat()

        class _MockKey:
            def __init__(self, x=1.0):
                self.co = types.SimpleNamespace(x=x, y=0.0)
                self.interpolation = "BEZIER"

        class _MockFCurve:
            def __init__(self, dp):
                self.data_path = dp
                self.keyframe_points = [_MockKey(1.0), _MockKey(2.0)]

        class _MockAction:
            def __init__(self, name):
                self.name = name
                self.fcurves = []
                self.layers = []

        class _MockConstraint:
            def __init__(self, name="IK_Switch"):
                self.name = name
                self.influence = 1.0
                self.mute = False

            def driver_remove(self, _prop):
                pass

        class _MockPoseBone:
            def __init__(self, name):
                self.name = name
                self.rotation_mode = "QUATERNION"
                self.rotation_quaternion = _MockQuat()
                self.rotation_euler = (0.0, 0.0, 0.0)
                self.location = _MockVec()
                self.scale = (1.0, 1.0, 1.0)
                self.bone = types.SimpleNamespace(matrix_local=_MockMat())
                self.constraints = [_MockConstraint("IK_Hand")] if name.startswith("MCH_SWITCH_") else []
                self._props = (
                    {"ARM_IK_FK.L": 1.0, "ARM_IK_FK.R": 1.0, "LEG_IK_FK.L": 1.0, "LEG_IK_FK.R": 1.0, "HEAD_FOLLOW": 0.0}
                    if name == "PROPERTIES"
                    else {}
                )
                self.keyframed = []

            def keys(self):
                return self._props.keys()

            def __contains__(self, k):
                return k in self._props

            def __getitem__(self, k):
                return self._props[k]

            def __setitem__(self, k, v):
                self._props[k] = v

            def keyframe_insert(self, data_path="", frame=1):
                self.keyframed.append((data_path, frame))

        class _MockObject:
            def __init__(self, name, obj_type="EMPTY", data=None):
                self.name = name
                self.type = obj_type
                self.data = data
                self.location = _MockVec()
                self.rotation_euler = (0.0, 0.0, 0.0)
                self.scale = (1.0, 1.0, 1.0)
                self.parent = None
                self.parent_type = "OBJECT"
                self.parent_bone = ""
                self.matrix_parent_inverse = _MockMat()
                self.modifiers = []
                self.constraints = types.SimpleNamespace(new=lambda **_kw: types.SimpleNamespace(target=None, track_axis="", up_axis=""))
                self.hide_viewport = False
                self.hide_render = False
                self.show_in_front = False
                self.animation_data = types.SimpleNamespace(action=None, drivers=[])
                if obj_type == "ARMATURE":
                    bnames = ["ROOT", "PROPERTIES", "MCH_SWITCH_Hand.L"] + REQUIRED_MRXENO_BONES
                    self.pose = types.SimpleNamespace(bones=_BoneMap({b: _MockPoseBone(b) for b in bnames}))

            def animation_data_create(self):
                if not self.animation_data:
                    self.animation_data = types.SimpleNamespace(action=None, drivers=[])

            def keyframe_insert(self, **_kw):
                pass

        class _BoneMap(dict):
            def __iter__(self):
                return iter(self.values())

        class _Collection(list):
            def __init__(self, name="Collection"):
                super().__init__()
                self.name = name
                self.objects = self
                self.children = _CollectionList()
                self.hide_viewport = False
                self.hide_render = False

            def get(self, name):
                return next((x for x in self if getattr(x, "name", None) == name), None)

            def link(self, obj):
                if obj not in self:
                    self.append(obj)

            def new(self, name):
                c = _Collection(name)
                self.append(c)
                return c

            def remove(self, obj, **_kw):
                if obj in self:
                    super().remove(obj)

        class _CollectionList(list):
            def get(self, name):
                return next((x for x in self if getattr(x, "name", None) == name), None)

            def new(self, name):
                c = _Collection(name)
                self.append(c)
                return c

            def link(self, obj):
                if obj not in self:
                    self.append(obj)

            def remove(self, obj, **_kw):
                if obj in self:
                    super().remove(obj)

        arm_mock = _MockObject("Roblox_R15", "ARMATURE")
        mesh_mock = _MockObject("Head", "MESH", data=types.SimpleNamespace(users=1))
        mesh_mock.parent = arm_mock
        objs = _Collection("Objects")
        objs.extend([arm_mock, mesh_mock])
        actions = _CollectionList()
        cols = _CollectionList()
        bg_node = types.SimpleNamespace(inputs=[types.SimpleNamespace(default_value=None), types.SimpleNamespace(default_value=None)])
        bsdf_node = types.SimpleNamespace(inputs={"Base Color": types.SimpleNamespace(default_value=None), "Roughness": types.SimpleNamespace(default_value=None)})
        world_mock = types.SimpleNamespace(use_nodes=True, node_tree=types.SimpleNamespace(nodes={"Background": bg_node}))
        scene_mock = types.SimpleNamespace(
            collection=_Collection("Scene"),
            render=types.SimpleNamespace(engine="BLENDER_EEVEE_NEXT", fps=24, resolution_x=1920, resolution_y=1080, use_simplify=False, simplify_subdivision=0),
            eevee=types.SimpleNamespace(taa_render_samples=32),
            view_settings=types.SimpleNamespace(view_transform="Standard"),
            world=world_mock,
            camera=None,
            frame_start=1,
            frame_end=1,
            frame_set=lambda _f: None,
        )

        mock_bpy = types.ModuleType("bpy")
        mock_bpy.data = types.SimpleNamespace(
            objects=objs,
            collections=cols,
            actions=actions,
            meshes=types.SimpleNamespace(new=lambda n: types.SimpleNamespace(users=1, materials=[]), remove=lambda _d: None),
            armatures=types.SimpleNamespace(remove=lambda _d: None),
            cameras=types.SimpleNamespace(new=lambda n: types.SimpleNamespace(lens=45, dof=types.SimpleNamespace(use_dof=False, focus_object=None, aperture_fstop=4.0), animation_data_create=lambda: None, animation_data=types.SimpleNamespace(action=None), keyframe_insert=lambda **_kw: None), remove=lambda _d: None),
            lights=types.SimpleNamespace(new=lambda name="", type="AREA": types.SimpleNamespace(energy=0, color=(1, 1, 1), size=1), remove=lambda _d: None),
            worlds=types.SimpleNamespace(new=lambda n: world_mock),
            materials=types.SimpleNamespace(new=lambda n: types.SimpleNamespace(use_nodes=True, node_tree=types.SimpleNamespace(nodes={"Principled BSDF": bsdf_node}))),
        )
        mock_bpy.data.objects.new = lambda name, data=None, object_data=None: _MockObject(name, "EMPTY", data if data is not None else object_data)
        mock_bpy.data.actions.new = lambda name="Act": _MockAction(name)
        mock_bpy.context = types.SimpleNamespace(scene=scene_mock, window_manager=None)
        mock_bpy.types = types.SimpleNamespace(
            Mesh=type("Mesh", (), {}),
            Armature=type("Armature", (), {}),
            Camera=type("Camera", (), {}),
            Light=type("Light", (), {}),
            RenderSettings=types.SimpleNamespace(bl_rna=types.SimpleNamespace(properties={"engine": types.SimpleNamespace(enum_items={"BLENDER_EEVEE_NEXT": True})})),
        )
        mock_bpy.ops = types.SimpleNamespace(wm=types.SimpleNamespace(open_mainfile=lambda **_kw: None))

        mock_bmesh = types.ModuleType("bmesh")
        mock_bmesh.new = lambda: types.SimpleNamespace(verts=[], to_mesh=lambda _m: None, free=lambda: None)
        mock_bmesh.ops = types.SimpleNamespace(create_grid=lambda *_a, **_kw: None, create_cube=lambda *_a, **_kw: None, scale=lambda *_a, **_kw: None)

        mock_mathutils = types.ModuleType("mathutils")
        mock_mathutils.Euler = _MockEuler
        mock_mathutils.Matrix = _MockMat
        mock_mathutils.Vector = _MockVec
        mock_mathutils.Quaternion = _MockQuat

        saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", "mathutils")}
        sys.modules["bpy"] = mock_bpy
        sys.modules["bmesh"] = mock_bmesh
        sys.modules["mathutils"] = mock_mathutils
        try:
            exec(compile(script, "<generated_blender_mock>", "exec"), {"__name__": "__main__"})
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        props = arm_mock.pose.bones["PROPERTIES"]
        self.assertEqual(props["ARM_IK_FK.L"], 0.0)
        self.assertEqual(props["ARM_IK_FK.R"], 0.0)
        self.assertEqual(props["LEG_IK_FK.L"], 0.0)
        self.assertEqual(props["LEG_IK_FK.R"], 0.0)
        for bone in REQUIRED_MRXENO_BONES:
            pb = arm_mock.pose.bones[bone]
            self.assertGreaterEqual(len(pb.keyframed), 1, f"Mock bone {bone} was never keyframed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
