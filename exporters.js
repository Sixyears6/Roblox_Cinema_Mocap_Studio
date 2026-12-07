import * as THREE from './vendor/three/build/three.module.js';
import rigConfig from './rig_config.json' with { type: 'json' };

const ROBLOX_STUD_SCALE = rigConfig.ROBLOX_STUD_SCALE;
const RIG_SCALE = rigConfig.RIG_SCALE;
const ID_QUAT = new THREE.Quaternion(0, 0, 0, 1);

const safeNum = (v, fallback = 0) => (Number.isFinite(v) ? v : fallback);

function sanitizeQuat(q, fallback = ID_QUAT) {
  let x, y, z, w;
  if (Array.isArray(q)) {
    x = q[0]; y = q[1]; z = q[2]; w = q[3];
  } else if (q && typeof q === 'object') {
    x = q.x; y = q.y; z = q.z; w = q.w;
  }
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !Number.isFinite(w)) {
    return new THREE.Quaternion(fallback.x, fallback.y, fallback.z, fallback.w).normalize();
  }
  const lenSq = x * x + y * y + z * z + w * w;
  if (lenSq < 1e-12) {
    return new THREE.Quaternion(fallback.x, fallback.y, fallback.z, fallback.w).normalize();
  }
  const inv = 1 / Math.sqrt(lenSq);
  return new THREE.Quaternion(x * inv, y * inv, z * inv, w * inv);
}

export function generateBlenderPythonScriptFromPayload(payload = {}, config = {}) {
  const frames = payload.frames || [];
  const maxActors = Math.max(1, payload.maxActors || 1);
  const isShorts = Boolean(payload.isShorts);
  const useAutoCam = Boolean(config.useAutoCam);
  const assetPathJson = JSON.stringify(config.assetPath || '');
  const assetExtJson = JSON.stringify(config.assetExt || '');
  const sceneSetJson = JSON.stringify(config.sceneSet || null);
  const playFps = Math.max(24, Number(config.playFps) || 24);
  const moodHex = config.moodHex || { sky: '#393939', floor: '#333333', key: '#FFF7EB' };

  return `# ==============================================================================
# ROBLOX CINEMA MOCAP STUDIO v9.0 — 19-JOINT ARTICULATED R15 + DIRECT QUATERNIONS
# Calibrated for MrXen0_R15RIG_v1.2.blend (5.0u tall, +Y Front, FK/IK retargeted)
# Zero bpy.ops/context dependency · Separate Action per R15 Actor · Anti-Flip F-Curves
# ==============================================================================
import bpy, bmesh, math, os
from mathutils import Euler, Matrix, Quaternion, Vector

null, true, false = None, True, False
FRAMES_DATA = ${JSON.stringify(frames)}
MAX_ACTORS = max(1, ${maxActors}, max((len(fr.get("actors", [])) for fr in FRAMES_DATA), default=1))
IS_SHORTS = ${isShorts ? 'True' : 'False'}
USE_AUTO_CAM = ${useAutoCam ? 'True' : 'False'}
ROBLOX_ASSET_PATH = ${assetPathJson}
ROBLOX_ASSET_EXT = ${assetExtJson}
SCENE_SET = ${sceneSetJson}
AUTO_MOOD = ${JSON.stringify(moodHex)}

# Exact rigid rotation P (det=+1): Three.js (+X Left, +Y Up, +Z Front) -> Blender (-X Left, +Y Front, +Z Up)
P = Matrix(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
P_T = P.transposed()
RIG_SCALE = ${RIG_SCALE}

def three_to_blender_vec(v3, scale=RIG_SCALE):
    return Vector((-v3[0] * scale, v3[2] * scale, v3[1] * scale))

def three_quat_to_bone_quat(q_xyzw, bone_rest_m3):
    r_t = Quaternion((q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2])).normalized().to_matrix()
    r_b_world = P @ r_t @ P_T
    return (bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3).to_quaternion()

def three_euler_to_bone_quat(r_xyz, bone_rest_m3):
    r_t = Euler((r_xyz[0], r_xyz[1], r_xyz[2]), 'XYZ').to_matrix()
    r_b_world = P @ r_t @ P_T
    r_basis = bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3
    return r_basis.to_quaternion()

def get_three_quat(a_data, key):
    q_map = a_data.get("q")
    if isinstance(q_map, dict) and key in q_map:
        qx, qy, qz, qw = q_map[key]
        return Quaternion((qw, qx, qy, qz)).normalized()
    if key in a_data:
        rx, ry, rz = a_data[key]
        return Euler((rx, ry, rz), 'XYZ').to_quaternion()
    return Quaternion((1.0, 0.0, 0.0, 0.0))

def three_q_to_bone_quat(q_t, bone_rest_m3):
    r_t = q_t.normalized().to_matrix()
    r_b_world = P @ r_t @ P_T
    return (bone_rest_m3.transposed() @ r_b_world @ bone_rest_m3).to_quaternion()

def hex_rgba(h):
    h = h.lstrip('#')
    return (int(h[0:2],16)/255.0, int(h[2:4],16)/255.0, int(h[4:6],16)/255.0, 1.0)

def remove_obj_safe(obj):
    if not obj: return
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data and getattr(data, "users", 1) == 0:
        try:
            if isinstance(data, bpy.types.Mesh): bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Armature): bpy.data.armatures.remove(data)
            elif isinstance(data, bpy.types.Camera): bpy.data.cameras.remove(data)
            elif isinstance(data, bpy.types.Light): bpy.data.lights.remove(data)
        except Exception:
            pass

USING_BLEND_RIG = (ROBLOX_ASSET_EXT == ".blend" and ROBLOX_ASSET_PATH and os.path.exists(ROBLOX_ASSET_PATH))
existing_base = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE' and "_Actor" not in o.name), None)

if USING_BLEND_RIG and existing_base is None:
    bpy.ops.wm.open_mainfile(filepath=ROBLOX_ASSET_PATH)
elif not USING_BLEND_RIG and existing_base is None:
    for o in list(bpy.data.objects):
        remove_obj_safe(o)

scene = bpy.context.scene

for old_col_name in [c.name for c in list(bpy.data.collections) if c.name.startswith("Actor_") or c.name == "AI_3D_Scene_Set"]:
    col = bpy.data.collections.get(old_col_name)
    if col:
        for o in list(col.objects):
            remove_obj_safe(o)
        bpy.data.collections.remove(col)

for o in list(bpy.data.objects):
    if (
        "_Actor" in o.name
        or o.name.startswith("Plane")
        or o.name in ("Studio_Floor", "Cinema_Cam", "Cinema_Cam_Target", "Cinema_Key_Light", "Cinema_Fill_Light", "Cinema_Rim_Light")
    ):
        remove_obj_safe(o)

for act in list(bpy.data.actions):
    if act.name.startswith("Mocap_Actor") or act.name.startswith("Mocap_Cam"):
        bpy.data.actions.remove(act)

scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items else 'BLENDER_EEVEE'
scene.render.fps = ${playFps}
scene.render.resolution_x = 1080 if IS_SHORTS else 1920
scene.render.resolution_y = 1920 if IS_SHORTS else 1080
scene.eevee.taa_render_samples = 32
scene.render.use_simplify = True
scene.render.simplify_subdivision = 1
scene.view_settings.view_transform = 'AgX'

world = scene.world or bpy.data.worlds.new("CinemaWorld")
scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
sky_hex = (SCENE_SET.get("world", {}).get("skyColor") if SCENE_SET else None) or AUTO_MOOD["sky"]
if bg:
    bg.inputs[0].default_value = hex_rgba(sky_hex)
    bg.inputs[1].default_value = 0.55

def create_bmesh_object(name, build_fn, loc=(0, 0, 0), rot_euler=(0, 0, 0), col=None):
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    build_fn(bm)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    (col or scene.collection).objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot_euler
    return obj

fl = create_bmesh_object(
    "Studio_Floor",
    lambda bm: bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=40.0),
    loc=(0, 0, 0),
)
fm = bpy.data.materials.new("FloorMat"); fm.use_nodes = True
fl_hex = (SCENE_SET.get("world", {}).get("floorColor") if SCENE_SET else None) or AUTO_MOOD["floor"]
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = hex_rgba(fl_hex)
fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
fl.data.materials.append(fm)

def add_light(name, loc, target_loc, energy, color, size=6.0):
    ld = bpy.data.lights.new(name=name, type='AREA')
    ld.energy, ld.color, ld.size = energy, color[:3], size
    lo = bpy.data.objects.new(name=name, object_data=ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    direction = Vector(target_loc) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

add_light("Cinema_Key_Light", (-8.0, 10.0, 12.0), (0, 0, 3.0), 1400, hex_rgba(AUTO_MOOD["key"]), 7.0)
add_light("Cinema_Fill_Light", (9.5, 7.5, 6.5), (0, 0, 3.0), 500, (0.86, 0.92, 1.0), 9.0)
add_light("Cinema_Rim_Light", (4.5, -10.0, 9.5), (0, 0, 3.5), 1800, (1.0, 1.0, 1.0), 5.0)

if SCENE_SET and SCENE_SET.get("props"):
    set_col = bpy.data.collections.new("AI_3D_Scene_Set")
    scene.collection.children.link(set_col)
    for idx, p in enumerate(SCENE_SET["props"]):
        bloc = tuple(three_to_blender_vec(p.get("pos", [0, 0.5, -2])))
        sz = [v * RIG_SCALE for v in p.get("size", [1, 1, 1])]
        ptype = p.get("type", "box")
        if ptype == "point_light":
            ld = bpy.data.lights.new(name=f"SetLight_{idx}", type='POINT')
            ld.energy = p.get("energy", 80) * 180
            ld.color = hex_rgba(p.get("color", "#FFF3D6"))[:3]
            lo = bpy.data.objects.new(name=f"SetLight_{idx}", object_data=ld)
            set_col.objects.link(lo); lo.location = bloc
            continue
        rot_e = (0, 0, math.radians(p["rotY"])) if p.get("rotY") else (0, 0, 0)
        label = p.get("label", f"Prop_{idx}")
        if ptype == "cylinder":
            obj = create_bmesh_object(label, lambda bm, s=sz: bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=s[0]*0.5, radius2=s[0]*0.5, depth=s[1]), bloc, rot_e, set_col)
        elif ptype == "sphere":
            obj = create_bmesh_object(label, lambda bm, s=sz: bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=s[0]*0.5), bloc, rot_e, set_col)
        else:
            def _make_box(bm, s=sz):
                bmesh.ops.create_cube(bm, size=1.0)
                bmesh.ops.scale(bm, vec=(s[0], s[2], s[1]), verts=bm.verts)
            obj = create_bmesh_object(label, _make_box, bloc, rot_e, set_col)
            bev = obj.modifiers.new("Bevel", type='BEVEL')
            bev.width = min(0.08, min(sz)*0.08); bev.segments = 2
        m = bpy.data.materials.new(f"SetMat_{idx}"); m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = hex_rgba(p.get("color", "#D6D1C4"))
        b.inputs["Roughness"].default_value = p.get("roughness", 0.65)
        obj.data.materials.append(m)

base_arm = bpy.data.objects.get("Roblox_R15") or next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
actor_arms = []
actor_Visual_Groups = []

if base_arm:
    base_arm.animation_data_create()
    base_arm.animation_data.action = None
    base_arm.location = (0.0, 0.0, 0.0)
    base_arm.rotation_euler = (0.0, 0.0, 0.0)
    base_arm.scale = (1.0, 1.0, 1.0)
    for pb in base_arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    base_meshes = [
        o for o in bpy.data.objects
        if o.type == 'MESH' and "_Actor" not in o.name and not o.name.startswith("WGT") and (
            o.parent == base_arm
            or any(m.type == 'ARMATURE' and m.object == base_arm for m in o.modifiers)
        )
    ]
    actor_arms.append(base_arm)
    actor_Visual_Groups.append([base_arm] + base_meshes)

    for ai in range(1, MAX_ACTORS):
        act_col = bpy.data.collections.new(f"Actor_{ai+1}_R15")
        scene.collection.children.link(act_col)

        dup_arm = base_arm.copy()
        dup_arm.data = base_arm.data.copy()
        dup_arm.name = f"Roblox_R15_Actor{ai+1}"
        dup_arm.animation_data_create()
        dup_arm.animation_data.action = None
        act_col.objects.link(dup_arm)

        if dup_arm.animation_data.drivers:
            for fc in dup_arm.animation_data.drivers:
                for var in fc.driver.variables:
                    for tgt in var.targets:
                        if tgt.id == base_arm:
                            tgt.id = dup_arm

        dup_group = [dup_arm]
        for bm in base_meshes:
            dm = bm.copy()
            dm.data = bm.data.copy()
            dm.name = f"{bm.name}_Actor{ai+1}"
            if bm.animation_data:
                dm.animation_data_clear()
            if bm.parent == base_arm:
                dm.parent = dup_arm
                dm.parent_type = bm.parent_type
                dm.parent_bone = bm.parent_bone
                dm.matrix_parent_inverse = bm.matrix_parent_inverse.copy()
            for mod in dm.modifiers:
                if mod.type == 'ARMATURE' and mod.object == base_arm:
                    mod.object = dup_arm
            act_col.objects.link(dm)
            dup_group.append(dm)

        actor_arms.append(dup_arm)
        actor_Visual_Groups.append(dup_group)

MRXENO_EXACT_MAP = {
    "lt": "TORSO",
    "mt": "LowTorso",
    "ut": "UpTorso",
    "hd": "HEAD",
    "lua": "FK_UpperArm.L", "lla": "FK_LowerArm.L", "lh": "FK_Hand.L",
    "rua": "FK_UpperArm.R", "rla": "FK_LowerArm.R", "rh": "FK_Hand.R",
    "lul": "FK_UpperLeg.L", "lll": "FK_LowerLeg.L", "lf": "FK_Foot.L",
    "rul": "FK_UpperLeg.R", "rll": "FK_LowerLeg.R", "rf": "FK_Foot.R",
}

arm_rest_m3 = []
for ai, arm_obj in enumerate(actor_arms):
    arm_obj.show_in_front = False
    arm_obj.animation_data_create()
    unique_act = bpy.data.actions.new(name=f"Mocap_Actor{ai+1}_Action")
    arm_obj.animation_data.action = unique_act

    props_bone = arm_obj.pose.bones.get("PROPERTIES")
    if props_bone:
        for pk in ("ARM_IK_FK.L", "ARM_IK_FK.R", "LEG_IK_FK.L", "LEG_IK_FK.R"):
            if pk in props_bone.keys():
                props_bone[pk] = 0.0
                props_bone.keyframe_insert(data_path=f'["{pk}"]', frame=1)
        if "HEAD_FOLLOW" in props_bone.keys():
            props_bone["HEAD_FOLLOW"] = 1.0

    m3_map = {}
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        m3_map[pb.name] = pb.bone.matrix_local.to_3x3().normalized()
        if pb.name.startswith("MCH_SWITCH_"):
            for c in pb.constraints:
                if "IK" in c.name.upper():
                    c.driver_remove("influence")
                    c.influence = 0.0
                    c.mute = True
    arm_rest_m3.append(m3_map)

wgt_col = bpy.data.collections.get("WGTS")
if wgt_col:
    wgt_col.hide_viewport = True
    wgt_col.hide_render = True

cam_target = bpy.data.objects.new("Cinema_Cam_Target", None)
scene.collection.objects.link(cam_target)
cam_target.location = (0, 0, 1.35 * RIG_SCALE)
cam_target.animation_data_create()
cam_target.animation_data.action = bpy.data.actions.new(name="Mocap_CamTarget_Action")

cd = bpy.data.cameras.new("Cinema_Cam"); cd.lens = 45; cd.dof.use_dof = True; cd.dof.focus_object = cam_target; cd.dof.aperture_fstop = 4.0
cd.animation_data_create()
cd.animation_data.action = bpy.data.actions.new(name="Mocap_CamLens_Action")

co = bpy.data.objects.new("Cinema_Cam", cd); scene.collection.objects.link(co); scene.camera = co
co.animation_data_create()
co.animation_data.action = bpy.data.actions.new(name="Mocap_Cam_Action")
tr = co.constraints.new(type='TRACK_TO'); tr.target = cam_target; tr.track_axis = 'TRACK_NEGATIVE_Z'; tr.up_axis = 'UP_Y'

prev_quats = [{} for _ in actor_arms]
prev_vis = [None for _ in actor_arms]
cut_frames = set()
max_f = 1
t0_offset = FRAMES_DATA[0]["t"] if FRAMES_DATA else 0.0

def insert_bone_quat(arm_obj, m3_map, q_hist, bname, q_three, f, is_cut):
    pb = arm_obj.pose.bones.get(bname)
    if not pb or bname not in m3_map:
        return None
    q = three_q_to_bone_quat(q_three, m3_map[bname])
    if not is_cut and bname in q_hist and q_hist[bname].dot(q) < 0.0:
        q.negate()
    q_hist[bname] = q.copy()
    pb.rotation_quaternion = q
    pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
    return pb

for idx_it, it in enumerate(FRAMES_DATA):
    f = max(1, int(round((it.get("t", 0.0) - t0_offset) * ${playFps})) + 1)
    if f > max_f: max_f = f
    is_cut = bool(it.get("cut", False)) and idx_it > 0
    if is_cut:
        cut_frames.add(f)

    present_ids = {}
    for rank, a_data in enumerate(it.get("actors", [])):
        aid = a_data.get("id", rank)
        if 0 <= aid < len(actor_arms):
            present_ids[aid] = a_data

    for aid, arm_obj in enumerate(actor_arms):
        is_present = aid in present_ids
        if prev_vis[aid] != is_present:
            hide_flag = not is_present
            for g_obj in actor_Visual_Groups[aid]:
                if g_obj != arm_obj:
                    g_obj.hide_viewport = hide_flag
                    g_obj.hide_render = hide_flag
                    g_obj.keyframe_insert(data_path="hide_viewport", frame=f)
                    g_obj.keyframe_insert(data_path="hide_render", frame=f)
            prev_vis[aid] = is_present

        if not is_present:
            continue

        a_data = present_ids[aid]
        m3_map = arm_rest_m3[aid]
        q_hist = prev_quats[aid]

        if "root" in a_data:
            arm_obj.location = three_to_blender_vec(a_data["root"], RIG_SCALE)
            arm_obj.keyframe_insert(data_path="location", frame=f)

        q_lt = get_three_quat(a_data, "lt")
        q_mt = get_three_quat(a_data, "mt")
        q_ut = get_three_quat(a_data, "ut")
        q_nk = get_three_quat(a_data, "nk")
        q_hd = get_three_quat(a_data, "hd")
        q_lc = get_three_quat(a_data, "lc")
        q_lua = get_three_quat(a_data, "lua")
        q_rc = get_three_quat(a_data, "rc")
        q_rua = get_three_quat(a_data, "rua")

        # Explicit composed-quaternion rules for MrXen0_R15RIG_v1.2.blend hierarchy
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["lt"], q_lt @ q_mt, f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["mt"], q_mt.inverted(), f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["ut"], q_ut, f, is_cut)
        insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["hd"], q_nk @ q_hd, f, is_cut)

        pb_ua_l = insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["lua"], q_lc @ q_lua, f, is_cut)
        if pb_ua_l and "clavLocL" in a_data:
            pb_ua_l.location = m3_map[MRXENO_EXACT_MAP["lua"]].transposed() @ three_to_blender_vec(a_data["clavLocL"], RIG_SCALE)
            pb_ua_l.keyframe_insert(data_path="location", frame=f)

        pb_ua_r = insert_bone_quat(arm_obj, m3_map, q_hist, MRXENO_EXACT_MAP["rua"], q_rc @ q_rua, f, is_cut)
        if pb_ua_r and "clavLocR" in a_data:
            pb_ua_r.location = m3_map[MRXENO_EXACT_MAP["rua"]].transposed() @ three_to_blender_vec(a_data["clavLocR"], RIG_SCALE)
            pb_ua_r.keyframe_insert(data_path="location", frame=f)

        for k in ("lla", "lh", "rla", "rh", "lul", "lll", "lf", "rul", "rll", "rf"):
            bname = MRXENO_EXACT_MAP[k]
            insert_bone_quat(arm_obj, m3_map, q_hist, bname, get_three_quat(a_data, k), f, is_cut)

    if USE_AUTO_CAM and "cam" in it:
        c = it["cam"]
        co.location = three_to_blender_vec([c["panX"], c["tiltY"], c["distZ"]], RIG_SCALE)
        co.keyframe_insert(data_path="location", frame=f)
        cam_target.location = three_to_blender_vec([c.get("targetX", 0), max(0.85, c["tiltY"] - 0.15), c.get("targetZ", 0)], RIG_SCALE)
        cam_target.keyframe_insert(data_path="location", frame=f)
        cd.lens = c["focal"]; cd.keyframe_insert(data_path="lens", frame=f)

def iter_action_fcurves(act):
    if not act: return
    if hasattr(act, "fcurves") and len(act.fcurves) > 0:
        for fc in act.fcurves: yield fc
    elif hasattr(act, "layers"):
        for layer in act.layers:
            for strip in getattr(layer, "strips", []):
                for cb in getattr(strip, "channelbags", []):
                    for fc in getattr(cb, "fcurves", []):
                        yield fc

for act in bpy.data.actions:
    if act.name.startswith("Mocap_"):
        for fc in iter_action_fcurves(act):
            is_hide = "hide_" in getattr(fc, "data_path", "")
            kps = fc.keyframe_points
            n_kp = len(kps)
            for idx_kp, kp in enumerate(kps):
                if is_hide:
                    kp.interpolation = 'CONSTANT'
                elif idx_kp + 1 < n_kp and int(round(kps[idx_kp + 1].co.x)) in cut_frames:
                    kp.interpolation = 'CONSTANT'
                else:
                    kp.interpolation = 'LINEAR'

scene.frame_start, scene.frame_end = 1, max_f
scene.frame_set(1)

if getattr(bpy.context, "window_manager", None):
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.type = 'MATERIAL'
                        if space.region_3d:
                            space.region_3d.view_perspective = 'CAMERA'

print(f"EXACT MRXEN0 MULTI-ACTOR v9.0 ({len(actor_arms)} R15 · {max_f} frames · 19-Joint Actions) IMPORTED OK!")
`;
}

export function generateRobloxLuaScriptFromPayload(payload = {}, sceneName = 'scene_01') {
  const safeName = String(sceneName || 'scene_01').replace(/[^a-zA-Z0-9_-]/g, '_') || 'scene_01';
  const frames = payload.frames || [];

  const getQ = (aData, shortKey) => {
    if (aData?.q && Array.isArray(aData.q[shortKey])) {
      return sanitizeQuat(aData.q[shortKey]);
    }
    if (Array.isArray(aData?.[shortKey])) {
      const [rx, ry, rz] = aData[shortKey];
      return sanitizeQuat(
        new THREE.Quaternion().setFromEuler(new THREE.Euler(safeNum(rx), safeNum(ry), safeNum(rz), 'XYZ'))
      );
    }
    return new THREE.Quaternion(0, 0, 0, 1);
  };

  // Conjugate Three.js quaternion (+X Left, +Y Up, +Z Front) by R_y(pi) -> Roblox R15 (-X Left, +Y Up, -Z Front)
  const toRobloxQuatArr = (q) => {
    const nq = sanitizeQuat(q);
    return [
      Number((-nq.x).toFixed(5)),
      Number(nq.y.toFixed(5)),
      Number((-nq.z).toFixed(5)),
      Number(nq.w.toFixed(5)),
    ];
  };

  const fmtQ = (q) => `{${toRobloxQuatArr(q).join(',')}}`;

  const rows = frames.map((fr) => {
    const a = (fr.actors && fr.actors[0]) || fr;
    const r = Array.isArray(a.root) ? a.root : [0, 0, 0];
    const tx = Number((-safeNum(r[0]) * ROBLOX_STUD_SCALE).toFixed(4));
    const ty = Number((safeNum(r[1]) * ROBLOX_STUD_SCALE).toFixed(4));
    const tz = Number((-safeNum(r[2]) * ROBLOX_STUD_SCALE).toFixed(4));

    const qLt = getQ(a, 'lt');
    const qMt = getQ(a, 'mt');
    const qUt = getQ(a, 'ut');
    const qNk = getQ(a, 'nk');
    const qHd = getQ(a, 'hd');
    const qLc = getQ(a, 'lc');
    const qLua = getQ(a, 'lua');
    const qRc = getQ(a, 'rc');
    const qRua = getQ(a, 'rua');

    const qUtCombined = qMt.clone().multiply(qUt);
    const qHdCombined = qNk.clone().multiply(qHd);
    const qLuaCombined = qLc.clone().multiply(qLua);
    const qRuaCombined = qRc.clone().multiply(qRua);

    const fields = [
      `t=${Number(safeNum(fr.t).toFixed(3))}`,
      `pos={${tx},${ty},${tz}}`,
      `lt=${fmtQ(qLt)}`,
      `ut=${fmtQ(qUtCombined)}`,
      `hd=${fmtQ(qHdCombined)}`,
      `lua=${fmtQ(qLuaCombined)}`,
      `lla=${fmtQ(getQ(a, 'lla'))}`,
      `lh=${fmtQ(getQ(a, 'lh'))}`,
      `rua=${fmtQ(qRuaCombined)}`,
      `rla=${fmtQ(getQ(a, 'rla'))}`,
      `rh=${fmtQ(getQ(a, 'rh'))}`,
      `lul=${fmtQ(getQ(a, 'lul'))}`,
      `lll=${fmtQ(getQ(a, 'lll'))}`,
      `lf=${fmtQ(getQ(a, 'lf'))}`,
      `rul=${fmtQ(getQ(a, 'rul'))}`,
      `rll=${fmtQ(getQ(a, 'rll'))}`,
      `rf=${fmtQ(getQ(a, 'rf'))}`,
    ];
    return `  {${fields.join(', ')}}`;
  }).join(',\n');

  return `-- ROBLOX CINEMA MOCAP v5.0 (15-PART R15 KEYFRAMESEQUENCE · QUATERNION + STUD SCALE)
local ServerStorage = game:GetService("ServerStorage")
local frames = {
${rows}
}
local ks = Instance.new("KeyframeSequence")
ks.Name = "CinemaMocap_${safeName}"
ks.Loop = false
ks.Priority = Enum.AnimationPriority.Action2
local function makePose(name, q, parent, pos)
	local p = Instance.new("Pose")
	p.Name = name
	p.Weight = 1
	local tx, ty, tz = 0, 0, 0
	if pos then
		tx, ty, tz = pos[1], pos[2], pos[3]
	end
	p.CFrame = CFrame.new(tx, ty, tz, q[1], q[2], q[3], q[4])
	p.Parent = parent
	return p
end
for _, f in ipairs(frames) do
	local kf = Instance.new("Keyframe")
	kf.Time = f.t
	local hrp = Instance.new("Pose")
	hrp.Name = "HumanoidRootPart"
	hrp.CFrame = CFrame.new()
	hrp.Parent = kf
	local lt = makePose("LowerTorso", f.lt, hrp, f.pos)
	local ut = makePose("UpperTorso", f.ut, lt)
	makePose("Head", f.hd, ut)
	local lua = makePose("LeftUpperArm", f.lua, ut)
	local lla = makePose("LeftLowerArm", f.lla, lua)
	makePose("LeftHand", f.lh, lla)
	local rua = makePose("RightUpperArm", f.rua, ut)
	local rla = makePose("RightLowerArm", f.rla, rua)
	makePose("RightHand", f.rh, rla)
	local lul = makePose("LeftUpperLeg", f.lul, lt)
	local lll = makePose("LeftLowerLeg", f.lll, lul)
	makePose("LeftFoot", f.lf, lll)
	local rul = makePose("RightUpperLeg", f.rul, lt)
	local rll = makePose("RightLowerLeg", f.rll, rul)
	makePose("RightFoot", f.rf, rll)
	kf.Parent = ks
end
ks.Parent = ServerStorage
print("Da tao xong KeyframeSequence: ServerStorage." .. ks.Name)
`;
}