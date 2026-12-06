import sys
import traceback
from pathlib import Path
import bpy

LOG_FILE = Path(r"c:\Users\ADMIN\Downloads\Roblox_Cinema_Mocap_Studio\assets\mrxeno_r15_rig\export_log.txt")
lines = []
def log(msg):
    lines.append(str(msg))
    LOG_FILE.write_text("\n".join(lines), encoding="utf-8")

try:
    argv = sys.argv
    out_glb = argv[argv.index("--") + 1] if "--" in argv else r"c:\Users\ADMIN\Downloads\Roblox_Cinema_Mocap_Studio\assets\mrxeno_r15_rig\MrXen0_R15RIG_v1.2.glb"
    log(f"BLENDER_VERSION: {bpy.app.version_string}")

    # Make sure we are in OBJECT mode cleanly (file may be saved in POSE mode)
    if bpy.context.active_object and bpy.context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    # Unhide all view layer collections except WGTS
    def unhide_layer_col(lc):
        if "wgt" not in lc.name.lower():
            lc.exclude = False
            lc.hide_viewport = False
        for c in lc.children:
            unhide_layer_col(c)
    unhide_layer_col(bpy.context.view_layer.layer_collection)

    for o in bpy.data.objects:
        try:
            o.select_set(False)
        except Exception:
            pass

    R15_MESH_NAMES = {
        "head", "uppertorso", "lowertorso",
        "leftupperarm", "leftlowerarm", "lefthand",
        "rightupperarm", "rightlowerarm", "righthand",
        "leftupperleg", "leftlowerleg", "leftfoot",
        "rightupperleg", "rightlowerleg", "rightfoot",
    }
    selected = []
    for o in bpy.data.objects:
        if o.type == 'MESH':
            base = o.name.split(".")[0].lower().replace(" ", "")
            if base in R15_MESH_NAMES:
                o.hide_viewport = False
                o.hide_set(False)
                o.select_set(True)
                selected.append(o.name)

    if not selected:
        for o in bpy.data.objects:
            col_names = [c.name.lower() for c in o.users_collection]
            if o.type == 'MESH' and not any("wgt" in cn for cn in col_names):
                o.hide_viewport = False
                o.hide_set(False)
                o.select_set(True)
                selected.append(o.name)

    log(f"SELECTED_REAL_MESHES ({len(selected)}): {selected}")

    # Print bone names & exact rest positions for accurate pivot alignment
    arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if arm:
        log(f"ARMATURE: {arm.name} | POSE_BONES: {[b.name for b in arm.pose.bones]}")

    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
    )
    log(f"EXPORT_GLB_SUCCESS: {out_glb} ({Path(out_glb).stat().st_size} bytes)")
except Exception:
    log("ERROR:\n" + traceback.format_exc())
