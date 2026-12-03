"""Run inside Blender: blender -b -P blender/turntable.py -- <barrel|crate> <out_dir> <frames> <width> <height>

Builds a prop with procedural materials and renders a full turn with EEVEE.
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

kind, out, frames, width, height = sys.argv[sys.argv.index("--") + 1:]
out, frames = Path(out).resolve(), int(frames)
out.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, color, metallic, roughness, worn=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    if worn:
        noise, ramp, coords = (nodes.new(t) for t in ("ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeTexCoord"))
        noise.inputs["Scale"].default_value = 5
        noise.inputs["Detail"].default_value = 10
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.52, 0.60
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*color, 1), (*worn, 1)
        links.new(coords.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add(mesh_op, mat, bevel=0.02, **kwargs):
    mesh_op(**kwargs)
    obj = bpy.context.object
    obj.data.materials.append(mat)
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width, mod.segments, mod.limit_method = bevel, 3, "ANGLE"
    obj.parent = pivot
    return obj


pivot = bpy.data.objects.new("Pivot", None)
scene.collection.objects.link(pivot)
cube, cylinder, torus = (getattr(bpy.ops.mesh, f"primitive_{n}_add") for n in ("cube", "cylinder", "torus"))
steel = material("M_Steel", (0.30, 0.31, 0.30), 1.0, 0.35)

if kind == "barrel":
    paint = material("M_Paint", (0.42, 0.60, 0.03), 0.2, 0.42, worn=(0.10, 0.045, 0.02))
    body = add(cylinder, paint, vertices=96, radius=0.58, depth=1.7, location=(0, 0, 0.85))
    for z in (0.03, 0.58, 1.12, 1.67):
        add(torus, steel, major_radius=0.585, minor_radius=0.03, major_segments=96, location=(0, 0, z))
    add(cylinder, steel, 0.01, vertices=32, radius=0.09, depth=0.06, location=(0.3, 0.1, 1.72))
    add(cylinder, steel, 0.005, vertices=32, radius=0.045, depth=0.05, location=(-0.33, -0.1, 1.72))
    # A plate, so that the rotation can be read
    plate = material("M_Plate", (0.75, 0.74, 0.68), 0.1, 0.5)
    add(cube, plate, 0.01, size=1, location=(0, -0.585, 0.85), scale=(0.34, 0.03, 0.26))
else:
    wood = material("M_Wood", (0.30, 0.15, 0.06), 0.0, 0.65, worn=(0.15, 0.07, 0.03))
    add(cube, wood, size=1.2, location=(0, 0, 0.62))
    for x in (-0.6, 0.6):
        for y in (-0.6, 0.6):
            add(cube, steel, size=1, location=(x, y, 0.62), scale=(0.16, 0.16, 1.26))
            add(cube, steel, size=1, location=(0, y, 0.62 + x), scale=(1.2, 0.1, 0.12))
            add(cube, steel, size=1, location=(y, 0, 0.62 + x), scale=(0.1, 1.2, 0.12))
    add(cube, material("M_Label", (0.42, 0.60, 0.03), 0.1, 0.5), size=1, location=(0, -0.62, 0.62), scale=(0.5, 0.04, 0.3))

for obj in pivot.children:
    for poly in obj.data.polygons:
        poly.use_smooth = obj.name.startswith(("Torus", "Cylinder"))
    if obj.name.startswith("Cylinder"):
        obj.data.set_sharp_from_angle(angle=math.radians(35))

bpy.ops.mesh.primitive_plane_add(size=200)
bpy.context.object.data.materials.append(material("M_Floor", (0.010, 0.011, 0.008), 0.0, 0.6))


def light(name, location, energy, size, color):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = energy, size, color
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector((0, 0, 0.8)) - obj.location).to_track_quat("-Z", "Y").to_euler()


light("Key", (-3, -3.2, 4), 420, 2.0, (1.0, 0.93, 0.82))
light("Rim", (1.6, 3.4, 4.2), 320, 1.2, (0.75, 1.0, 0.55))
light("Fill", (4, -3, 1.6), 70, 3.0, (0.7, 0.8, 1.0))
world = bpy.data.worlds.new("World")
world.use_nodes = True
next(n for n in world.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (0.004, 0.0045, 0.003, 1)
scene.world = world

camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
camera.location = (0, -5.4, 1.9)
camera.rotation_euler = (Vector((0, 0, 0.83)) - camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.lens = 50
scene.camera = camera

scene.render.engine = "BLENDER_EEVEE"
scene.eevee.use_gtao = scene.eevee.use_ssr = True
scene.eevee.taa_render_samples = 48
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.resolution_x, scene.render.resolution_y = int(width), int(height)
for i in range(frames):
    pivot.rotation_euler[2] = 2 * math.pi * i / frames
    scene.render.filepath = str(out / f"{i:04d}.png")
    bpy.ops.render.render(write_still=True)
