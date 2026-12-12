export const SKIRT_PHYSICS_PROFILES = Object.freeze({
  soft: Object.freeze({
    label: 'Mềm',
    radiusRatio: 0.24,
    lengthScale: 1.04,
    margin: 0.015,
    tension: 5,
    compression: 5,
    shear: 2,
    bending: 0.25,
    mass: 0.18,
    damping: 1,
    qualitySteps: 8,
    pinStiffness: 0.75,
  }),
  medium: Object.freeze({
    label: 'Vừa',
    radiusRatio: 0.28,
    lengthScale: 1.06,
    margin: 0.02,
    tension: 15,
    compression: 15,
    shear: 8,
    bending: 1,
    mass: 0.3,
    damping: 2,
    qualitySteps: 12,
    pinStiffness: 0.5,
  }),
  hard: Object.freeze({
    label: 'Cứng',
    radiusRatio: 0.32,
    lengthScale: 1.08,
    margin: 0.025,
    tension: 30,
    compression: 30,
    shear: 15,
    bending: 3,
    mass: 0.45,
    damping: 4,
    qualitySteps: 16,
    pinStiffness: 0.35,
  }),
});

export function generateBlenderSkirtPhysicsScript(profileName = 'medium') {
  const profile = SKIRT_PHYSICS_PROFILES[profileName];
  if (!profile) {
    throw new RangeError(`Unknown skirt physics profile: ${profileName}`);
  }

  const profileJson = JSON.stringify(profile);
  return `import bpy
import math
from mathutils import Matrix, Vector

PROFILE_NAME = ${JSON.stringify(profileName)}
PROFILE = ${profileJson}
COLLIDER_COLLECTION_NAME = "Mocap_Skirt_Colliders"
COLLIDER_PREFIX = "Mocap_LegCapsule_"
DISTANCE_CONSTRAINT_NAME = "Mocap Skirt Bone Distance"
SKIRT_NAME_TOKENS = ("skirt", "dress", "cloth", "vay")
LEG_BONES = {
    "LeftThigh": ("FK_UpperLeg.L", "LeftUpperLeg", "leftUpperLeg", "UpperLeg_L"),
    "LeftCalf": ("FK_LowerLeg.L", "LeftLowerLeg", "leftLowerLeg", "LowerLeg_L"),
    "RightThigh": ("FK_UpperLeg.R", "RightUpperLeg", "rightUpperLeg", "UpperLeg_R"),
    "RightCalf": ("FK_LowerLeg.R", "RightLowerLeg", "rightLowerLeg", "LowerLeg_R"),
}
# Override any individual capsule with radius_ratio, length_scale, and/or margin.
COLLIDER_OVERRIDES = {
    "LeftThigh": {},
    "LeftCalf": {},
    "RightThigh": {},
    "RightCalf": {},
}


def choose_armature():
    active = bpy.context.object
    if active and active.type == "ARMATURE":
        return [active]
    actor_armatures = sorted(
        (
            obj for obj in bpy.data.objects
            if obj.type == "ARMATURE" and obj.name.startswith("Roblox_R15_Actor")
        ),
        key=lambda obj: obj.name,
    )
    if actor_armatures:
        return actor_armatures
    named = bpy.data.objects.get("Roblox_R15")
    if named and named.type == "ARMATURE":
        return [named]
    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if len(armatures) == 1:
        return armatures
    raise RuntimeError(
        "Select the target armature or provide Roblox_R15 / Roblox_R15_Actor*; "
        f"found {len(armatures)} armatures."
    )


def make_capsule_mesh(name, radius, total_length):
    half_segment = max(total_length * 0.5 - radius, 0.0)
    segments = 20
    rings = []
    for step in range(9):
        angle = -math.pi * 0.5 + step * math.pi / 16.0
        rings.append((-half_segment + radius * math.sin(angle), radius * math.cos(angle)))
    for step in range(1, 9):
        angle = step * math.pi / 16.0
        rings.append((half_segment + radius * math.sin(angle), radius * math.cos(angle)))

    vertices = []
    for z, ring_radius in rings:
        for side in range(segments):
            angle = 2.0 * math.pi * side / segments
            vertices.append((ring_radius * math.cos(angle), ring_radius * math.sin(angle), z))

    faces = []
    for ring in range(len(rings) - 1):
        for side in range(segments):
            next_side = (side + 1) % segments
            a = ring * segments + side
            b = ring * segments + next_side
            c = (ring + 1) * segments + next_side
            d = (ring + 1) * segments + side
            faces.append((a, b, c, d))
    faces.append(tuple(reversed(range(segments))))
    faces.append(tuple((len(rings) - 1) * segments + side for side in range(segments)))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def get_collider_collection(scene):
    collection = bpy.data.collections.get(COLLIDER_COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(COLLIDER_COLLECTION_NAME)
        scene.collection.children.link(collection)
    return collection


def attach_capsule(armature, collection, label, bone_name):
    pose_bone = armature.pose.bones[bone_name]
    bone_length = max(float(pose_bone.length), 0.001)
    override = COLLIDER_OVERRIDES.get(label, {})
    radius_ratio = override.get("radius_ratio", PROFILE["radiusRatio"])
    length_scale = override.get("length_scale", PROFILE["lengthScale"])
    margin = override.get("margin", PROFILE["margin"])
    radius = bone_length * radius_ratio + margin
    length = bone_length * length_scale + margin * 2.0
    object_name = COLLIDER_PREFIX + armature.name + "_" + label
    obj = bpy.data.objects.get(object_name)
    mesh = make_capsule_mesh(object_name + "_Mesh", radius, length)

    if obj is None:
        obj = bpy.data.objects.new(object_name, mesh)
        collection.objects.link(obj)
    else:
        old_mesh = obj.data
        obj.data = mesh
        if old_mesh and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)
        if obj.name not in collection.objects:
            collection.objects.link(obj)

    direction = (
        armature.matrix_world.to_3x3() @ (pose_bone.tail - pose_bone.head)
    ).normalized()
    center = armature.matrix_world @ ((pose_bone.head + pose_bone.tail) * 0.5)
    world_matrix = Matrix.Translation(center) @ direction.to_track_quat("Z", "Y").to_matrix().to_4x4()
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    obj.matrix_parent_inverse = (armature.matrix_world @ pose_bone.matrix).inverted()
    obj.matrix_world = world_matrix
    obj.display_type = "WIRE"
    obj.color = (0.12, 0.58, 0.95, 1.0)
    obj.hide_render = True
    if not any(mod.type == "COLLISION" for mod in obj.modifiers):
        obj.modifiers.new(name="Leg Cloth Collision", type="COLLISION")
    return obj


def find_skirt_meshes():
    selected = [
        obj for obj in bpy.context.selected_objects
        if obj.type == "MESH" and any(token in obj.name.casefold() for token in SKIRT_NAME_TOKENS)
    ]
    if selected:
        return selected
    return [
        obj for obj in bpy.data.objects
        if obj.type == "MESH" and any(token in obj.name.casefold() for token in SKIRT_NAME_TOKENS)
    ]


def configure_skirt_mesh(skirt):
    cloth = next((mod for mod in skirt.modifiers if mod.type == "CLOTH"), None)
    if cloth is None:
        cloth = skirt.modifiers.new(name="Mocap Skirt Cloth", type="CLOTH")

    pin_name = "Mocap_Skirt_Pin"
    pin_group = skirt.vertex_groups.get(pin_name)
    if pin_group is None:
        pin_group = skirt.vertex_groups.new(name=pin_name)
    elif pin_group:
        pin_group.remove(list(range(len(skirt.data.vertices))))

    coordinates = [vertex.co for vertex in skirt.data.vertices]
    if coordinates:
        vertical_values = [float(co.z) for co in coordinates]
        vertical_min = min(vertical_values)
        vertical_max = max(vertical_values)
        vertical_range = vertical_max - vertical_min
        pin_threshold = vertical_max - vertical_range * 0.12
        pin_indices = [
            vertex.index
            for vertex in skirt.data.vertices
            if float(vertex.co.z) >= pin_threshold
        ]
        for vertex_index in pin_indices:
            pin_group.add([vertex_index], 1.0, "REPLACE")
        if hasattr(cloth.settings, "vertex_group_mass"):
            cloth.settings.vertex_group_mass = pin_name

    settings = cloth.settings
    settings.quality = PROFILE["qualitySteps"]
    settings.tension_stiffness = PROFILE["tension"]
    settings.compression_stiffness = PROFILE["compression"]
    settings.shear_stiffness = PROFILE["shear"]
    settings.bending_stiffness = PROFILE["bending"]
    settings.mass = PROFILE["mass"]
    settings.air_damping = PROFILE["damping"]
    if hasattr(settings, "pin_stiffness"):
        settings.pin_stiffness = PROFILE["pinStiffness"]

    collision = cloth.collision_settings
    collision.use_collision = True
    collision.use_self_collision = False
    collision.distance_min = PROFILE["margin"]

    armature_indices = [
        index for index, modifier in enumerate(skirt.modifiers)
        if modifier.type == "ARMATURE"
    ]
    cloth_index = list(skirt.modifiers).index(cloth)
    if armature_indices and cloth_index < max(armature_indices):
        skirt.modifiers.move(cloth_index, max(armature_indices))

    print(
        f"[Skirt Physics] Cloth configured on {skirt.name}; "
        "self-collision is disabled."
    )


def constrain_skirt_bones(armature):
    bones = armature.pose.bones
    skirt_bones = {
        bone.name for bone in bones
        if any(token in bone.name.casefold() for token in SKIRT_NAME_TOKENS)
    }
    count = 0

    def add_limit(child, parent):
        nonlocal count
        if child.name == parent.name:
            return
        constraint = next(
            (item for item in child.constraints if item.name == DISTANCE_CONSTRAINT_NAME),
            None,
        )
        if constraint is None:
            constraint = child.constraints.new(type="LIMIT_DISTANCE")
            constraint.name = DISTANCE_CONSTRAINT_NAME
        rest_distance = (
            child.bone.head_local - parent.bone.head_local
        ).length
        constraint.target = armature
        constraint.subtarget = parent.name
        constraint.owner_space = "POSE"
        constraint.target_space = "POSE"
        constraint.limit_mode = "LIMITDIST_INSIDE"
        constraint.distance = max(float(rest_distance), 0.001)
        count += 1

    for child_name in skirt_bones:
        child = bones[child_name]
        parent = child.parent
        if parent is None or parent.name not in skirt_bones:
            continue
        add_limit(child, parent)

    skirt_pose_bones = [bones[name] for name in sorted(skirt_bones)]
    depth_cache = {}
    def bone_depth(bone):
        if bone.name in depth_cache:
            return depth_cache[bone.name]
        depth = 0
        parent = bone.parent
        while parent is not None:
            if parent.name not in skirt_bones:
                break
            depth += 1
            parent = parent.parent
        depth_cache[bone.name] = depth
        return depth

    by_depth = {}
    for bone in skirt_pose_bones:
        by_depth.setdefault(bone_depth(bone), []).append(bone)

    for depth_bones in by_depth.values():
        if len(depth_bones) < 2:
            continue
        ordered = sorted(
            depth_bones,
            key=lambda bone: (
                round(float(bone.bone.head_local.x), 4),
                round(float(bone.bone.head_local.z), 4),
                bone.name,
            ),
        )
        for left, right in zip(ordered, ordered[1:]):
            add_limit(right, left)

    depth_numbers = sorted(by_depth)
    for upper_depth, lower_depth in zip(depth_numbers, depth_numbers[1:]):
        upper_bones = by_depth[upper_depth]
        lower_bones = by_depth[lower_depth]
        for upper in upper_bones:
            if not lower_bones:
                break
            nearest = min(
                lower_bones,
                key=lambda lower: (lower.bone.head_local - upper.bone.head_local).length,
            )
            if nearest.parent is not upper:
                add_limit(nearest, upper)
    return count


armatures = choose_armature()
missing = [
    f"{armature.name}: {label}"
    for armature in armatures
    for label, candidates in LEG_BONES.items()
    if not any(armature.pose.bones.get(name) for name in candidates)
]
if missing:
    raise RuntimeError(
        "Required thigh/calf bones not found for: "
        + ", ".join(missing)
        + ". Rename/map the rig bones before running this setup."
    )

collection = get_collider_collection(bpy.context.scene)
created = []
for armature in armatures:
    for label, candidates in LEG_BONES.items():
        bone_name = next(name for name in candidates if armature.pose.bones.get(name))
        created.append(attach_capsule(armature, collection, label, bone_name))

skirts = find_skirt_meshes()
if not skirts:
    print(
        "[Skirt Physics] Leg capsules are ready, but no skirt mesh was found. "
        "Name the mesh with 'skirt', 'dress', 'cloth', or 'vay' and rerun."
    )
else:
    for skirt in skirts:
        configure_skirt_mesh(skirt)

constraint_count = sum(constrain_skirt_bones(armature) for armature in armatures)
if constraint_count == 0:
    print(
        "[Skirt Physics] No skirt-bone chain found; no distance constraints "
        "were added. Name the chain bones with 'skirt', 'dress', 'cloth', or 'vay'."
    )
else:
    print(f"[Skirt Physics] Added/updated {constraint_count} skirt bone distance constraints.")

print(
    f"[Skirt Physics] Profile: {PROFILE['label']}; "
    f"created/updated {len(created)} bone-parented leg capsules on "
    f"{len(armatures)} armature(s). "
    "Bone parenting keeps colliders synchronized with animation."
)
`;
}
