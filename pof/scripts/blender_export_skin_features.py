"""Export bone-parented FSO collision and attachment markers from Blender.

Authoring convention:
  fso_collision_<name>  Mesh box parented to an armature bone
  fso_attachment_<name> Empty parented to an armature bone
  fso_turret_<name>     Empty parented to an armature bone; local +Z is its normal

Run from Blender after saving the .blend:
  blender model.blend --background --python blender_export_skin_features.py -- output.features
"""

import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector


FEATURE_PREFIXES = ("fso_collision_", "fso_attachment_", "fso_turret_")


def output_path() -> Path:
    try:
        separator = sys.argv.index("--")
        return Path(sys.argv[separator + 1])
    except (ValueError, IndexError):
        raise SystemExit("usage: blender ... --python blender_export_skin_features.py -- output.features")


def pof_vector(vector: Vector) -> Vector:
    # Blender is Z-up. POF uses the same handedness with axes (X, Z, Y).
    return Vector((vector.x, vector.z, vector.y))


def clean_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return name[:31]


def bone_name(obj: bpy.types.Object) -> str:
    if obj.parent is None or obj.parent.type != "ARMATURE" or obj.parent_type != "BONE":
        raise RuntimeError(f"{obj.name}: FSO feature must be parented directly to an armature bone")
    if any(character.isspace() or character == "#" for character in obj.parent_bone):
        raise RuntimeError(f"{obj.name}: bone names used by FSO features cannot contain whitespace or '#'")
    return obj.parent_bone


def values(vector: Vector) -> str:
    return " ".join(f"{component:.9g}" for component in vector)


def collision_line(obj: bpy.types.Object, name: str) -> str:
    if obj.type != "MESH":
        raise RuntimeError(f"{obj.name}: collision feature must be a mesh box")

    corners = [Vector(corner) for corner in obj.bound_box]
    minimum = Vector(tuple(min(corner[axis] for corner in corners) for axis in range(3)))
    maximum = Vector(tuple(max(corner[axis] for corner in corners) for axis in range(3)))
    center_local = (minimum + maximum) * 0.5
    half = (maximum - minimum) * 0.5
    center = pof_vector(obj.matrix_world @ center_local)
    basis = obj.matrix_world.to_3x3()
    axes = [
        pof_vector(basis @ Vector((half.x, 0.0, 0.0))),
        pof_vector(basis @ Vector((0.0, half.y, 0.0))),
        pof_vector(basis @ Vector((0.0, 0.0, half.z))),
    ]
    if min(axis.length for axis in axes) <= 0.00001:
        raise RuntimeError(f"{obj.name}: collision box has a zero-sized axis")
    return f"collision {name} {bone_name(obj)} {values(center)} {' '.join(values(axis) for axis in axes)}"


def point_line(obj: bpy.types.Object, kind: str, name: str) -> str:
    if obj.type != "EMPTY":
        raise RuntimeError(f"{obj.name}: {kind} feature must be an Empty")
    position = pof_vector(obj.matrix_world.translation)
    if kind == "attachment":
        return f"attachment {name} {bone_name(obj)} {values(position)}"

    normal = pof_vector(obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    return f"turret {name} {bone_name(obj)} {values(position)} {values(normal)}"


def main() -> None:
    lines = ["# FSO skin features v1; coordinates are already in POF space"]
    names = set()
    for obj in sorted(bpy.context.scene.objects, key=lambda item: item.name):
        prefix = next((candidate for candidate in FEATURE_PREFIXES if obj.name.startswith(candidate)), None)
        if prefix is None:
            continue
        name = clean_name(obj.name[len(prefix) :])
        if not name or name in names:
            raise RuntimeError(f"{obj.name}: feature names must be non-empty and unique after sanitizing")
        names.add(name)
        if prefix == "fso_collision_":
            lines.append(collision_line(obj, name))
        elif prefix == "fso_attachment_":
            lines.append(point_line(obj, "attachment", name))
        else:
            lines.append(point_line(obj, "turret", name))

    if len(lines) == 1:
        raise RuntimeError("no FSO feature objects found")
    path = output_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"FSO_FEATURES: wrote {path} ({len(lines) - 1} features)")


main()
