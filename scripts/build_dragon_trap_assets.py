"""
build_dragon_trap_assets.py - Generates sculpted mid-poly PBR .glb assets for
Dragon Trap using Blender 5.1 bmesh profiles, lathes, swept curves, seamless
non-grid PBR textures, controlled 0.6-1.45 emissives, and single WebP (q=85) +
Draco level 6 export.

Usage:
  blender --background --python-exit-code 1 --python scripts/build_dragon_trap_assets.py -- \
    --styles-dir ../asset-pack-factory/styles/cozy-shop \
    --out-dir public/assets
"""

import argparse
import math
import os
import sys
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--styles-dir",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "asset-pack-factory",
            "styles",
            "cozy-shop",
        ),
    )
    parser.add_argument("--out-dir", default="public/assets")
    parser.add_argument("--webp-quality", type=int, default=85)
    parser.add_argument("--draco-level", type=int, default=6)
    parser.add_argument(
        "--only",
        choices=["all", "dragon", "knight", "stone_block", "wall_block", "obsidian_pillar"],
        default="all",
    )
    parser.add_argument("--base-stone-glb", default="")
    parser.add_argument("--base-wall-glb", default="")
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(
    name,
    albedo_path=None,
    normal_path=None,
    roughness_path=None,
    base_color=(0.5, 0.5, 0.5, 1.0),
    roughness=0.65,
    metallic=0.05,
    normal_strength=0.65,
    emission_color=None,
    emission_strength=0.0,
):
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    if albedo_path and os.path.exists(albedo_path):
        img = bpy.data.images.load(albedo_path, check_existing=True)
        img.colorspace_settings.name = "sRGB"
        img.pack()
        tex = nt.nodes.new(type="ShaderNodeTexImage")
        tex.image = img
        hsv = nt.nodes.new(type="ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = 0.0
        hsv.inputs["Value"].default_value = 1.18
        nt.links.new(tex.outputs["Color"], hsv.inputs["Color"])
        mix = nt.nodes.new(type="ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs[7].default_value = base_color
        nt.links.new(hsv.outputs["Color"], mix.inputs[6])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    if roughness_path and os.path.exists(roughness_path):
        r_img = bpy.data.images.load(roughness_path, check_existing=True)
        r_img.colorspace_settings.name = "Non-Color"
        r_img.pack()
        r_tex = nt.nodes.new(type="ShaderNodeTexImage")
        r_tex.image = r_img
        map_r = nt.nodes.new(type="ShaderNodeMapRange")
        map_r.inputs["To Min"].default_value = max(0.18, roughness - 0.14)
        map_r.inputs["To Max"].default_value = min(0.95, roughness + 0.14)
        nt.links.new(r_tex.outputs["Color"], map_r.inputs["Value"])
        nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    if normal_path and os.path.exists(normal_path):
        n_img = bpy.data.images.load(normal_path, check_existing=True)
        n_img.colorspace_settings.name = "Non-Color"
        n_img.pack()
        n_tex = nt.nodes.new(type="ShaderNodeTexImage")
        n_tex.image = n_img
        nmap = nt.nodes.new(type="ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(n_tex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emission_color is not None and emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    return mat


def tex_set(styles_dir, stem):
    return (
        os.path.join(styles_dir, f"{stem}.png"),
        os.path.join(styles_dir, f"{stem}_normal.png"),
        os.path.join(styles_dir, f"{stem}_roughness.png"),
    )


def apply_box_uv(obj, scale=1.2):
    me = obj.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    for poly in me.polygons:
        nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if nz >= nx and nz >= ny:
                uv[li].uv = (v.x * scale, v.y * scale)
            elif nx >= ny:
                uv[li].uv = (v.y * scale, v.z * scale)
            else:
                uv[li].uv = (v.x * scale, v.z * scale)


def set_smooth(obj, smooth=False):
    me = obj.data
    vals = [smooth] * len(me.polygons)
    me.polygons.foreach_set("use_smooth", vals)
    me.update()


def apply_facet_noise(obj, amp=0.004, freq=6.0, seed_offset=(0.0, 0.0, 0.0)):
    """Subtle hammered-metal / sculpted-stone vertex jitter matching RunicCrystalShrine."""
    me = obj.data
    off = Vector(seed_offset)
    for v in me.vertices:
        if v.normal.length > 1e-4:
            p = v.co * freq + off
            v.co += v.normal * (amp * noise.noise(p))
    me.update()


def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def add_lofted_tube(name, sections, mat, segs=16, cap_ends=True, smooth=True, uv_scale=1.5):
    """
    sections: list of (Vector center, rx, rz_or_ry, rot_x_rad, belly_squash)
    Sweeps elliptical rings along Y-axis / arbitrary tangent frames cleanly via bmesh.
    """
    bm = bmesh.new()
    rings = []
    n = len(sections)
    for i, sec in enumerate(sections):
        center, rx, ry = sec[0], sec[1], sec[2]
        if i == 0:
            tangent = (sections[1][0] - center).normalized()
        elif i == n - 1:
            tangent = (center - sections[i - 1][0]).normalized()
        else:
            tangent = (sections[i + 1][0] - sections[i - 1][0]).normalized()
        if tangent.length < 1e-5:
            tangent = Vector((0.0, 1.0, 0.0))
        up_ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.92 else Vector((0.0, -1.0, 0.0))
        right = tangent.cross(up_ref).normalized()
        up = right.cross(tangent).normalized()

        ring = []
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            offset = right * (math.cos(ang) * rx) + up * (math.sin(ang) * ry)
            v = bm.verts.new(center + offset)
            ring.append(v)
        rings.append(ring)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if cap_ends:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    assign_material(obj, mat)
    set_smooth(obj, smooth)
    apply_box_uv(obj, uv_scale)
    return obj


def add_lathe(name, profile, mat, segs=24, smooth=True, uv_scale=1.5, loc=(0.0, 0.0, 0.0)):
    """profile: list of (radius, z) bottom-to-top."""
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        if r <= 1e-4:
            v = bm.verts.new((0.0, 0.0, z))
            rings.append([v])
        else:
            ring = []
            for s in range(segs):
                ang = (2.0 * math.pi * s) / segs
                ring.append(bm.verts.new((math.cos(ang) * r, math.sin(ang) * r, z)))
            rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        if len(r0) == 1 and len(r1) > 1:
            for s in range(len(r1)):
                sn = (s + 1) % len(r1)
                bm.faces.new((r0[0], r1[sn], r1[s]))
        elif len(r1) == 1 and len(r0) > 1:
            for s in range(len(r0)):
                sn = (s + 1) % len(r0)
                bm.faces.new((r0[s], r0[sn], r1[0]))
        elif len(r0) > 1 and len(r1) > 1:
            for s in range(len(r0)):
                sn = (s + 1) % len(r0)
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    bpy.context.scene.collection.objects.link(obj)
    assign_material(obj, mat)
    set_smooth(obj, smooth)
    apply_box_uv(obj, uv_scale)
    return obj


def add_beveled_box(name, size, loc, mat, bevel_width=0.03, segments=2, smooth=False, uv_scale=1.2, rot=(0.0, 0.0, 0.0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel_width > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel_width,
            segments=segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = rot
    bpy.context.scene.collection.objects.link(obj)
    assign_material(obj, mat)
    set_smooth(obj, smooth)
    apply_box_uv(obj, uv_scale)
    return obj


def join_objects(objs, target_name, keep_origin=None):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    joined = bpy.context.active_object
    joined.name = target_name
    joined.data.name = target_name
    if keep_origin is not None:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        inv = Vector(keep_origin)
        for v in joined.data.vertices:
            v.co -= inv
        joined.location = inv
    else:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return joined


def ground_and_center_x_y(obj, min_z=0.0):
    bpy.context.view_layer.update()
    mw = obj.matrix_world
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for v in obj.data.vertices:
        wv = mw @ v.co
        mn.x = min(mn.x, wv.x)
        mn.y = min(mn.y, wv.y)
        mn.z = min(mn.z, wv.z)
        mx.x = max(mx.x, wv.x)
        mx.y = max(mx.y, wv.y)
        mx.z = max(mx.z, wv.z)
    shift = Vector(((mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5, mn.z - min_z))
    for v in obj.data.vertices:
        v.co -= shift
    obj.location = (0.0, 0.0, 0.0)
    obj.data.update()


def export_glb(out_path, webp_quality=85, draco_level=6):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="WEBP",
        export_image_quality=webp_quality,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=draco_level,
        export_draco_position_quantization=14,
        export_draco_normal_quantization=10,
        export_draco_texcoord_quantization=12,
    )
    size_kb = os.path.getsize(out_path) / 1024.0
    tris = sum(
        sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
        for o in bpy.data.objects
        if o.type == "MESH"
    )
    print(f"EXPORTED: {os.path.basename(out_path)} -> {size_kb:.1f} KB, {tris} tris")


def build_dragon_wing(side_sign, wing_name, pivot, mat_body, mat_wing):
    """Builds articulated wing with origin strictly at shoulder pivot."""
    parts = []
    # Leading swept bone arm (in world coords, then re-centered to pivot)
    arm_pts = [
        (Vector((pivot[0] + side_sign * 0.00, pivot[1] + 0.00, pivot[2] + 0.02)), 0.036, 0.032),
        (Vector((pivot[0] + side_sign * 0.24, pivot[1] - 0.06, pivot[2] + 0.26)), 0.030, 0.026),
        (Vector((pivot[0] + side_sign * 0.48, pivot[1] - 0.08, pivot[2] + 0.39)), 0.024, 0.022),
        (Vector((pivot[0] + side_sign * 0.70, pivot[1] + 0.04, pivot[2] + 0.34)), 0.015, 0.015),
    ]
    parts.append(add_lofted_tube(f"{wing_name}_Arm", arm_pts, mat_body, segs=7, smooth=False))

    # Three finger ribs radiating from wrist elbow
    wrist = Vector((pivot[0] + side_sign * 0.44, pivot[1] - 0.06, pivot[2] + 0.37))
    rib_tips = [
        Vector((pivot[0] + side_sign * 0.66, pivot[1] + 0.22, pivot[2] + 0.28)),
        Vector((pivot[0] + side_sign * 0.48, pivot[1] + 0.29, pivot[2] + 0.22)),
        Vector((pivot[0] + side_sign * 0.26, pivot[1] + 0.25, pivot[2] + 0.16)),
    ]
    for idx, tip in enumerate(rib_tips):
        mid = wrist.lerp(tip, 0.5) + Vector((0.0, 0.0, 0.03))
        parts.append(
            add_lofted_tube(
                f"{wing_name}_Rib{idx}",
                [(wrist, 0.016, 0.016), (mid, 0.012, 0.012), (tip, 0.007, 0.007)],
                mat_body,
                segs=6,
                smooth=False,
            )
        )

    # Scalloped double-sided thin membrane mesh
    bm = bmesh.new()
    shoulder = Vector((pivot[0] + side_sign * 0.02, pivot[1] + 0.02, pivot[2] + 0.02))
    hip_anchor = Vector((pivot[0] + side_sign * 0.02, pivot[1] + 0.24, pivot[2] - 0.04))
    outer_curve = [
        Vector((pivot[0] + side_sign * 0.24, pivot[1] - 0.06, pivot[2] + 0.25)),
        wrist,
        Vector((pivot[0] + side_sign * 0.70, pivot[1] + 0.04, pivot[2] + 0.33)),
        rib_tips[0],
        rib_tips[1],
        rib_tips[2],
        hip_anchor,
    ]
    # Add mid-scallop verts slightly curved inward
    membrane_ring = [shoulder]
    for i, pt in enumerate(outer_curve):
        membrane_ring.append(pt)
        if i in (3, 4, 5):
            next_pt = outer_curve[i + 1]
            scallop = pt.lerp(next_pt, 0.5) + Vector((-side_sign * 0.03, -0.05, 0.02))
            membrane_ring.append(scallop)

    vs = [bm.verts.new(p) for p in membrane_ring]
    center_pt = sum((p for p in membrane_ring), Vector()) / len(membrane_ring)
    vc = bm.verts.new(center_pt + Vector((0.0, 0.0, 0.015)))
    for i in range(len(vs)):
        vn = vs[(i + 1) % len(vs)]
        bm.faces.new((vc, vs[i], vn))
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.016)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"{wing_name}_Membrane")
    bm.to_mesh(me)
    bm.free()

    mem_obj = bpy.data.objects.new(f"{wing_name}_Membrane", me)
    bpy.context.scene.collection.objects.link(mem_obj)
    assign_material(mem_obj, mat_wing)
    set_smooth(mem_obj, False)
    apply_box_uv(mem_obj, 1.5)
    parts.append(mem_obj)

    wing = join_objects(parts, wing_name, keep_origin=pivot)
    set_smooth(wing, False)
    return wing


def build_dragon(styles_dir, out_dir, webp_quality, draco_level):
    clear_scene()
    p_alb, p_nrm, p_rgh = tex_set(styles_dir, "cream_plaster")
    c_alb, c_nrm, c_rgh = tex_set(styles_dir, "copper_metal")

    mat_body = make_pbr_mat("DragonBody", p_alb, p_nrm, p_rgh, (0.62, 0.14, 0.14, 1.0), roughness=0.58, metallic=0.12, normal_strength=0.72)
    mat_belly = make_pbr_mat("DragonBelly", p_alb, p_nrm, p_rgh, (0.86, 0.64, 0.38, 1.0), roughness=0.62, metallic=0.08, normal_strength=0.55)
    mat_wing = make_pbr_mat("DragonWing", p_alb, p_nrm, p_rgh, (0.48, 0.10, 0.12, 1.0), roughness=0.66, metallic=0.05, normal_strength=0.5)
    mat_horn = make_pbr_mat("DragonHorn", p_alb, c_nrm, c_rgh, (0.86, 0.80, 0.66, 1.0), roughness=0.34, metallic=0.18, normal_strength=0.45)
    mat_eye = make_pbr_mat(
        "DragonEye",
        base_color=(1.0, 0.65, 0.15, 1.0),
        roughness=0.16,
        metallic=0.1,
        emission_color=(1.0, 0.62, 0.12, 1.0),
        emission_strength=1.2,
    )

    body_parts = []
    # Main torso + arched neck + snout facing -Y
    torso_sections = [
        (Vector((0.0, 0.28, 0.34)), 0.14, 0.13),
        (Vector((0.0, 0.14, 0.39)), 0.21, 0.19),
        (Vector((0.0, -0.02, 0.42)), 0.23, 0.21),
        (Vector((0.0, -0.17, 0.45)), 0.19, 0.18),
        (Vector((0.0, -0.27, 0.54)), 0.125, 0.125),
        (Vector((0.0, -0.34, 0.67)), 0.105, 0.105),
        (Vector((0.0, -0.40, 0.72)), 0.115, 0.10),
        (Vector((0.0, -0.52, 0.69)), 0.082, 0.068),
        (Vector((0.0, -0.61, 0.66)), 0.052, 0.044),
    ]
    torso = add_lofted_tube("TorsoNeckHead", torso_sections, mat_body, segs=10, smooth=False)
    apply_facet_noise(torso, amp=0.007, freq=5.5, seed_offset=(1.2, 0.4, 2.1))
    body_parts.append(torso)

    # Swept muscular tail curving gently up at tip (+Y)
    tail_sections = [
        (Vector((0.0, 0.24, 0.34)), 0.135, 0.125),
        (Vector((0.0, 0.42, 0.28)), 0.102, 0.095),
        (Vector((0.02, 0.58, 0.23)), 0.072, 0.068),
        (Vector((0.0, 0.73, 0.26)), 0.044, 0.042),
        (Vector((0.0, 0.84, 0.33)), 0.018, 0.018),
    ]
    tail = add_lofted_tube("Tail", tail_sections, mat_body, segs=8, smooth=False)
    apply_facet_noise(tail, amp=0.004, freq=6.0, seed_offset=(3.1, 1.5, 0.2))
    body_parts.append(tail)

    # Tail spade fin (Wing material accent for visual silhouette at tail tip)
    spade = add_beveled_box("TailSpade", (0.14, 0.16, 0.025), (0.0, 0.79, 0.30), mat_wing, bevel_width=0.008, segments=1, smooth=False, rot=(0.45, 0.0, math.pi / 4.0))
    body_parts.append(spade)

    # Segmented ventral belly plates facing -Y/down
    belly_sections = [
        (Vector((0.0, 0.18, 0.29)), 0.13, 0.055),
        (Vector((0.0, 0.00, 0.29)), 0.16, 0.062),
        (Vector((0.0, -0.17, 0.33)), 0.13, 0.052),
        (Vector((0.0, -0.28, 0.47)), 0.085, 0.036),
        (Vector((0.0, -0.35, 0.60)), 0.068, 0.030),
    ]
    body_parts.append(add_lofted_tube("BellyPlates", belly_sections, mat_belly, segs=8, smooth=False))

    # Dorsal spine ridge crests
    ridge_coords = [
        (0.0, 0.12, 0.56, 0.055),
        (0.0, -0.02, 0.62, 0.068),
        (0.0, -0.15, 0.64, 0.062),
        (0.0, -0.25, 0.68, 0.052),
        (0.0, 0.34, 0.42, 0.048),
        (0.0, 0.50, 0.34, 0.040),
    ]
    for idx, (x, y, z, h) in enumerate(ridge_coords):
        crest = add_beveled_box(
            f"Spine_{idx}",
            (0.028, 0.075, h * 1.4),
            (x, y, z + h * 0.2),
            mat_horn,
            bevel_width=0.008,
            segments=1,
            smooth=True,
            rot=(0.48, 0.0, 0.0),
        )
        body_parts.append(crest)

    # Swept horns
    for side in (-1.0, 1.0):
        horn_pts = [
            (Vector((side * 0.068, -0.36, 0.77)), 0.028, 0.026),
            (Vector((side * 0.115, -0.26, 0.85)), 0.020, 0.019),
            (Vector((side * 0.145, -0.14, 0.91)), 0.009, 0.009),
        ]
        body_parts.append(add_lofted_tube(f"Horn_{'L' if side < 0 else 'R'}", horn_pts, mat_horn, segs=6, smooth=False))

    # Glowing eyes
    for side in (-1.0, 1.0):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.028, location=(side * 0.082, -0.45, 0.73))
        eye = bpy.context.active_object
        eye.name = f"Eye_{'L' if side < 0 else 'R'}"
        assign_material(eye, mat_eye)
        set_smooth(eye, False)
        body_parts.append(eye)

    # Four sturdy clawed legs (hovering above z=0.12 like original)
    leg_defs = [
        (-1.0, -0.14, 0.34, -0.19, 0.19),
        (1.0, -0.14, 0.34, 0.19, 0.19),
        (-1.0, 0.16, 0.32, -0.20, 0.16),
        (1.0, 0.16, 0.32, 0.20, 0.16),
    ]
    for idx, (side, ly, lz, fx, fz) in enumerate(leg_defs):
        leg_pts = [
            (Vector((side * 0.17, ly, lz)), 0.072, 0.072),
            (Vector((fx, ly - 0.02, (lz + fz) * 0.5)), 0.052, 0.052),
            (Vector((fx, ly - 0.06, fz)), 0.055, 0.042),
        ]
        body_parts.append(add_lofted_tube(f"Leg_{idx}", leg_pts, mat_body, segs=7, smooth=False))

    body_obj = join_objects(body_parts, "DragonBodyMesh")
    set_smooth(body_obj, False)
    # Ensure exact min_z = 0.12 hover clearance
    ground_and_center_x_y(body_obj, min_z=0.12)

    build_dragon_wing(-1.0, "Wing_L", (-0.18, -0.02, 0.50), mat_body, mat_wing)
    build_dragon_wing(1.0, "Wing_R", (0.18, -0.02, 0.50), mat_body, mat_wing)

    export_glb(os.path.join(out_dir, "dragon.glb"), webp_quality, draco_level)


def build_knight_cuirass(mat_steel, mat_cobalt, mat_gold):
    """Sculpted anatomical breastplate with central V-keel, waist taper, and cobalt gussets."""
    parts = []
    # Inner cobalt surcoat / waist torso
    torso_bm = bmesh.new()
    # (z, half_x, y_front, y_back, keel_front)
    levels = [
        (0.41, 0.145, -0.105, 0.095, 0.012),
        (0.46, 0.155, -0.118, 0.102, 0.018),
        (0.54, 0.190, -0.140, 0.118, 0.028),
        (0.62, 0.215, -0.152, 0.128, 0.032),
        (0.69, 0.192, -0.132, 0.116, 0.022),
        (0.74, 0.125, -0.092, 0.088, 0.008),
    ]
    segs = 12
    rings = []
    for z, hx, yf, yb, keel in levels:
        ring = []
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            ca = math.cos(ang)
            sa = math.sin(ang)
            x = ca * hx
            if sa < 0.0:
                front_t = -sa
                y = yf * (front_t ** 0.85) - keel * (front_t ** 3.2)
            else:
                y = yb * (sa ** 0.92)
            ring.append(torso_bm.verts.new((x, y, z)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            torso_bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    torso_bm.faces.new(list(reversed(rings[0])))
    torso_bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(torso_bm, faces=torso_bm.faces)
    me = bpy.data.meshes.new("CuirassCore")
    torso_bm.to_mesh(me)
    torso_bm.free()
    core = bpy.data.objects.new("CuirassCore", me)
    bpy.context.scene.collection.objects.link(core)
    assign_material(core, mat_cobalt)
    set_smooth(core, False)
    apply_box_uv(core, 1.8)
    parts.append(core)

    # Outer sculpted steel chestplate shell sitting cleanly proud of cobalt core
    plate_bm = bmesh.new()
    p_levels = [
        (0.45, 0.130, -0.146, 0.024),
        (0.54, 0.184, -0.172, 0.036),
        (0.63, 0.206, -0.184, 0.038),
        (0.70, 0.174, -0.156, 0.024),
    ]
    p_cols = 7
    grid = []
    for z, hx, yf, keel in p_levels:
        row = []
        for c in range(p_cols):
            u = (c / (p_cols - 1)) * 2.0 - 1.0  # -1..1
            x = math.sin(u * 1.15) * hx
            curve = math.cos(u * 1.15)
            # Subtle V-keel down the center of the breastplate
            ridge = max(0.0, 1.0 - abs(u) * 3.0) * keel
            y = yf * (0.48 + 0.52 * curve) - ridge
            row.append(plate_bm.verts.new((x, y, z)))
        grid.append(row)
    for r in range(len(grid) - 1):
        for c in range(p_cols - 1):
            plate_bm.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
    bmesh.ops.solidify(plate_bm, geom=list(plate_bm.faces), thickness=0.022)
    bmesh.ops.recalc_face_normals(plate_bm, faces=plate_bm.faces)
    p_me = bpy.data.meshes.new("Breastplate")
    plate_bm.to_mesh(p_me)
    plate_bm.free()
    plate = bpy.data.objects.new("Breastplate", p_me)
    bpy.context.scene.collection.objects.link(plate)
    assign_material(plate, mat_steel)
    set_smooth(plate, False)
    apply_facet_noise(plate, amp=0.0035, freq=7.5, seed_offset=(2.0, 1.0, 0.5))
    apply_box_uv(plate, 1.8)
    parts.append(plate)

    # Gold V-chevron chest trim hugging outer steel breastplate
    for side in (-1.0, 1.0):
        pts = [
            (Vector((0.0, -0.214, 0.55)), 0.012, 0.010),
            (Vector((side * 0.102, -0.194, 0.625)), 0.011, 0.009),
            (Vector((side * 0.168, -0.146, 0.682)), 0.010, 0.008),
        ]
        parts.append(add_lofted_tube(f"ChestTrim_{side}", pts, mat_gold, segs=6, smooth=False))

    # Contoured steel gorget collar + gold upper lip
    gorget_profile = [
        (0.165, 0.695),
        (0.145, 0.720),
        (0.118, 0.752),
        (0.106, 0.772),
    ]
    parts.append(add_lathe("Gorget", gorget_profile, mat_steel, segs=10, smooth=False))
    parts.append(add_lathe("GorgetLip", [(0.114, 0.758), (0.120, 0.768), (0.110, 0.776)], mat_gold, segs=10, smooth=False))

    # Shoulder clasps securing cape at back of gorget
    for side in (-1.0, 1.0):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.026, location=(side * 0.145, 0.088, 0.715))
        clasp = bpy.context.active_object
        assign_material(clasp, mat_gold)
        set_smooth(clasp, False)
        parts.append(clasp)

    return parts


def build_layered_pauldron(side, mat_steel, mat_gold):
    """Three overlapping curved shoulder lames with rolled gold edge trim."""
    parts = []
    lames = [
        # (z_center, radius_x, radius_y, arc_tilt, z_height, is_top)
        (0.680, 0.115, 0.125, side * 0.36, 0.085, True),
        (0.625, 0.130, 0.132, side * 0.60, 0.072, False),
        (0.578, 0.118, 0.120, side * 0.74, 0.064, False),
    ]
    for idx, (zc, rx, ry, tilt, zh, is_top) in enumerate(lames):
        bm = bmesh.new()
        rows = 3
        cols = 6
        grid = []
        for r in range(rows):
            vt = r / (rows - 1)  # 0 bottom, 1 top
            z_off = (vt - 0.5) * zh
            flare = 1.0 + (1.0 - vt) * 0.10
            row = []
            for c in range(cols):
                u = (c / (cols - 1)) * 2.0 - 1.0  # front(-1) to back(+1)
                ang = u * 1.28
                # Wrap outward around shoulder on side (+X or -X)
                x = side * (math.cos(ang) * rx * flare)
                y = math.sin(ang) * ry * flare
                z = z_off - (u * u) * 0.012
                row.append(bm.verts.new((x, y, z)))
            grid.append(row)
        for r in range(rows - 1):
            for c in range(cols - 1):
                bm.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
        bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.016)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(f"Pauldron_{side}_{idx}")
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new(f"Pauldron_{side}_{idx}", me)
        obj.location = (side * (0.195 + idx * 0.022), 0.0, zc)
        obj.rotation_euler = (0.0, -tilt * 0.45, 0.0)
        bpy.context.scene.collection.objects.link(obj)
        assign_material(obj, mat_steel)
        set_smooth(obj, False)
        apply_box_uv(obj, 1.8)
        parts.append(obj)

        # Gold rolled edge hugging bottom lip of top and bottom lames
        if idx in (0, 2):
            trim_pts = []
            for c in range(6):
                u = (c / 5.0) * 2.0 - 1.0
                ang = u * 1.24
                lx = side * (math.cos(ang) * rx * 1.05)
                ly = math.sin(ang) * ry * 1.05
                lz = -zh * 0.48 - (u * u) * 0.012
                local_v = Euler((0.0, -tilt * 0.45, 0.0), "XYZ").to_matrix() @ Vector((lx, ly, lz))
                world_v = Vector((side * (0.195 + idx * 0.022), 0.0, zc)) + local_v
                trim_pts.append((world_v, 0.0085, 0.0085))
            parts.append(add_lofted_tube(f"PauldronTrim_{side}_{idx}", trim_pts, mat_gold, segs=5, smooth=False))

    # Raised haute-piece neck guard ridge on upper lame
    if side < 0:
        parts.append(
            add_beveled_box(
                "HautePiece_L",
                (0.020, 0.145, 0.068),
                (-0.185, 0.0, 0.728),
                mat_gold,
                bevel_width=0.006,
                segments=1,
                smooth=True,
                rot=(0.0, 0.18, 0.0),
            )
        )
    else:
        parts.append(
            add_beveled_box(
                "HautePiece_R",
                (0.020, 0.145, 0.056),
                (0.185, 0.0, 0.722),
                mat_gold,
                bevel_width=0.006,
                segments=1,
                smooth=True,
                rot=(0.0, -0.18, 0.0),
            )
        )
    return parts


def build_knight_helmet(mat_steel, mat_gold, mat_cape, mat_visor):
    """Heroic sculpted sallet/armet hybrid helm with recessed glowing visor and arching plume."""
    parts = []
    # Main sculpted dome slightly elongated front-to-back with central keel
    bm = bmesh.new()
    # (z, rx, ry_front, ry_back, keel)
    h_levels = [
        (0.752, 0.106, -0.098, 0.104, 0.006),
        (0.785, 0.128, -0.125, 0.130, 0.014),
        (0.825, 0.136, -0.138, 0.138, 0.016),  # jaw / lower visor
        (0.858, 0.120, -0.114, 0.142, 0.010),  # recessed eye-slit band
        (0.892, 0.138, -0.146, 0.140, 0.018),  # projecting brow ridge
        (0.945, 0.126, -0.128, 0.130, 0.020),
        (0.988, 0.088, -0.086, 0.092, 0.018),
        (1.012, 0.036, -0.032, 0.038, 0.010),
    ]
    segs = 12
    rings = []
    for z, rx, yf, yb, keel in h_levels:
        ring = []
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            ca = math.cos(ang)
            sa = math.sin(ang)
            x = ca * rx
            if sa < 0.0:
                ft = -sa
                y = yf * (ft ** 0.85) - keel * (ft ** 4.0)
            else:
                bt = sa
                y = yb * (bt ** 0.90) + keel * 0.55 * (bt ** 4.0)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("HelmDome")
    bm.to_mesh(me)
    bm.free()
    helm = bpy.data.objects.new("HelmDome", me)
    bpy.context.scene.collection.objects.link(helm)
    assign_material(helm, mat_steel)
    set_smooth(helm, False)
    apply_facet_noise(helm, amp=0.003, freq=8.5, seed_offset=(0.7, 2.3, 1.4))
    apply_box_uv(helm, 2.0)
    parts.append(helm)

    # Recessed glowing visor band tucked firmly under the brow ridge
    visor_pts = [
        (Vector((-0.078, -0.106, 0.858)), 0.010, 0.014),
        (Vector((-0.038, -0.122, 0.856)), 0.010, 0.015),
        (Vector((0.0, -0.128, 0.855)), 0.010, 0.015),
        (Vector((0.038, -0.122, 0.856)), 0.010, 0.015),
        (Vector((0.078, -0.106, 0.858)), 0.010, 0.014),
    ]
    parts.append(add_lofted_tube("VisorGlowStrip", visor_pts, mat_visor, segs=6, smooth=False))

    # Central vertical steel nose bar bisecting the visor + angled cheek guard bevels
    parts.append(add_beveled_box("VisorBridge", (0.016, 0.030, 0.056), (0.0, -0.144, 0.856), mat_steel, bevel_width=0.004, segments=1, smooth=False))
    # Sculpted protruding gold brow crown accent
    brow_pts = [
        (Vector((-0.112, -0.096, 0.888)), 0.011, 0.010),
        (Vector((-0.058, -0.140, 0.892)), 0.011, 0.011),
        (Vector((0.0, -0.162, 0.884)), 0.012, 0.012),
        (Vector((0.058, -0.140, 0.892)), 0.011, 0.011),
        (Vector((0.112, -0.096, 0.888)), 0.011, 0.010),
    ]
    parts.append(add_lofted_tube("HelmBrowTrim", brow_pts, mat_gold, segs=6, smooth=False))

    # Subtle steel faceplate cheek-guard vents / rivets
    for side in (-1.0, 1.0):
        for vi in range(3):
            parts.append(
                add_beveled_box(
                    f"Vent_{side}_{vi}",
                    (0.010, 0.022, 0.008),
                    (side * (0.048 + vi * 0.016), -0.142 + vi * 0.012, 0.806 - vi * 0.004),
                    mat_gold,
                    bevel_width=0.002,
                    segments=1,
                    smooth=True,
                )
            )

    # Gold crest comb running front-to-back over crown
    comb_pts = [
        (Vector((0.0, -0.075, 0.996)), 0.016, 0.020),
        (Vector((0.0, -0.015, 1.022)), 0.020, 0.026),
        (Vector((0.0, 0.055, 1.024)), 0.020, 0.026),
        (Vector((0.0, 0.115, 0.998)), 0.016, 0.020),
    ]
    parts.append(add_lofted_tube("HelmCrestComb", comb_pts, mat_gold, segs=6, smooth=False))

    # Flowing swept crimson horsehair plume arching from crest down behind neck
    plume_pts = [
        (Vector((0.0, -0.02, 1.032)), 0.024, 0.032),
        (Vector((0.0, 0.05, 1.062)), 0.034, 0.048),
        (Vector((0.0, 0.135, 1.055)), 0.036, 0.052),
        (Vector((0.0, 0.210, 1.005)), 0.028, 0.044),
        (Vector((0.0, 0.252, 0.922)), 0.018, 0.032),
        (Vector((0.0, 0.270, 0.835)), 0.010, 0.018),
    ]
    parts.append(add_lofted_tube("HelmPlume", plume_pts, mat_cape, segs=6, smooth=False))

    return parts


def build_curved_heater_shield(mat_cobalt, mat_gold, mat_leather):
    """Curved bmesh heater shield with flat top, gracefully tapered point, gold rim, and central boss."""
    parts = []
    # Outline parameterized across 7 rows x 9 cols (curved convex along X)
    bm = bmesh.new()
    # (z_local, half_width)
    rows_spec = [
        (0.185, 0.138),
        (0.125, 0.144),
        (0.055, 0.138),
        (-0.015, 0.118),
        (-0.085, 0.086),
        (-0.145, 0.046),
        (-0.195, 0.008),
    ]
    cols = 6
    grid = []
    for zl, hw in rows_spec:
        row = []
        for c in range(cols):
            u = (c / (cols - 1)) * 2.0 - 1.0
            xl = u * hw
            # Convex forward bow along -Y (faces out toward viewer)
            yl = -(1.0 - u * u) * 0.042
            row.append(bm.verts.new((xl, yl, zl)))
        grid.append(row)
    for r in range(len(grid) - 1):
        for c in range(cols - 1):
            bm.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.024)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("HeaterShieldBody")
    bm.to_mesh(me)
    bm.free()
    body = bpy.data.objects.new("HeaterShieldBody", me)
    assign_material(body, mat_cobalt)
    set_smooth(body, False)
    apply_box_uv(body, 2.2)
    bpy.context.scene.collection.objects.link(body)
    parts.append(body)

    # Raised gold perimeter rim built directly from exact shield border vertices
    rim_loop = []
    for c in range(cols):
        u = (c / (cols - 1)) * 2.0 - 1.0
        rim_loop.append(Vector((u * rows_spec[0][1], -(1.0 - u * u) * 0.042 - 0.006, rows_spec[0][0])))
    for zl, hw in rows_spec[1:]:
        rim_loop.append(Vector((hw, -0.006, zl)))
    for zl, hw in reversed(rows_spec[1:-1]):
        rim_loop.append(Vector((-hw, -0.006, zl)))
    rim_loop.append(rim_loop[0])
    rim_pts = [(p, 0.012, 0.014) for p in rim_loop]
    parts.append(add_lofted_tube("HeaterShieldRim", rim_pts, mat_gold, segs=6, cap_ends=False, smooth=True))

    # Central raised gold cross / diamond emblem & boss curved flush onto shield face
    parts.append(add_beveled_box("ShieldEmblemV", (0.024, 0.018, 0.250), (0.0, -0.048, 0.022), mat_gold, bevel_width=0.004, segments=1, smooth=True))
    cross_h_pts = []
    for c in range(7):
        u = (c / 6.0) * 2.0 - 1.0
        xl = u * 0.095
        yl = -(1.0 - (xl / 0.138) ** 2) * 0.042 - 0.008
        cross_h_pts.append((Vector((xl, yl, 0.055)), 0.010, 0.013))
    parts.append(add_lofted_tube("ShieldEmblemH", cross_h_pts, mat_gold, segs=6, smooth=True))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=0.028, location=(0.0, -0.054, 0.055))
    boss = bpy.context.active_object
    boss.scale = (1.0, 0.55, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(boss, mat_gold)
    set_smooth(boss, True)
    parts.append(boss)

    # Leather grip strap on inner side (+Y)
    parts.append(add_beveled_box("ShieldGrip", (0.095, 0.036, 0.032), (0.0, 0.024, 0.02), mat_leather, bevel_width=0.006, segments=1, smooth=True))

    # Position and orient cleanly on left forearm
    pivot = Vector((-0.285, -0.150, 0.455))
    rot_m = Euler((0.08, 0.0, 0.58), "XYZ").to_matrix().to_4x4()
    xform = Matrix.Translation(pivot) @ rot_m
    for obj in parts:
        obj.matrix_world = xform @ obj.matrix_world
    return parts


def build_broadsword(mat_steel, mat_gold, mat_leather):
    """Diamond cross-section tapered double-edged broadsword with flared crossguard & wheel pommel."""
    parts = []
    # Tapered diamond blade extending upward along +Z from guard at z=0
    bm = bmesh.new()
    # (z, half_width_x, half_thick_y)
    b_levels = [
        (0.015, 0.036, 0.014),
        (0.140, 0.033, 0.013),
        (0.320, 0.028, 0.011),
        (0.470, 0.021, 0.009),
        (0.555, 0.004, 0.003),
    ]
    rings = []
    for z, hx, hy in b_levels:
        rings.append([
            bm.verts.new((0.0, -hy, z)),
            bm.verts.new((hx, 0.0, z)),
            bm.verts.new((0.0, hy, z)),
            bm.verts.new((-hx, 0.0, z)),
        ])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(4):
            sn = (s + 1) % 4
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    tip = bm.verts.new((0.0, 0.0, 0.585))
    for s in range(4):
        sn = (s + 1) % 4
        bm.faces.new((rings[-1][s], rings[-1][sn], tip))
    bm.faces.new(list(reversed(rings[0])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("SwordBladeMesh")
    bm.to_mesh(me)
    bm.free()
    blade = bpy.data.objects.new("SwordBladeMesh", me)
    assign_material(blade, mat_steel)
    set_smooth(blade, False)
    apply_box_uv(blade, 2.4)
    bpy.context.scene.collection.objects.link(blade)
    parts.append(blade)

    # Flared curved gold crossguard with rounded quillon tips
    guard_pts = [
        (Vector((-0.098, 0.0, 0.024)), 0.016, 0.018),
        (Vector((-0.055, 0.0, 0.006)), 0.015, 0.017),
        (Vector((0.0, 0.0, 0.002)), 0.022, 0.026),
        (Vector((0.055, 0.0, 0.006)), 0.015, 0.017),
        (Vector((0.098, 0.0, 0.024)), 0.016, 0.018),
    ]
    parts.append(add_lofted_tube("SwordCrossguard", guard_pts, mat_gold, segs=10, smooth=True))

    # Leather-wrapped grip with thin gold collar ring
    parts.append(add_lathe("SwordGripMesh", [(0.018, -0.145), (0.021, -0.075), (0.020, -0.010)], mat_leather, segs=12, smooth=True))
    parts.append(add_lathe("SwordCollar", [(0.022, -0.080), (0.025, -0.072), (0.022, -0.064)], mat_gold, segs=12, smooth=True))

    # Faceted gold wheel pommel
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.032, depth=0.024, location=(0.0, 0.0, -0.168), rotation=(math.pi / 2.0, 0.0, 0.0))
    pommel = bpy.context.active_object
    bev = pommel.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.006
    bev.segments = 1
    bpy.ops.object.modifier_apply(modifier=bev.name)
    assign_material(pommel, mat_gold)
    set_smooth(pommel, False)
    parts.append(pommel)

    # Seat right inside the right gauntlet gripping forward-upward
    pivot = Vector((0.325, -0.155, 0.455))
    rot_m = Euler((-0.34, 0.08, -0.18), "XYZ").to_matrix().to_4x4()
    xform = Matrix.Translation(pivot) @ rot_m
    for obj in parts:
        obj.matrix_world = xform @ obj.matrix_world
    return parts


def build_knight(styles_dir, out_dir, webp_quality, draco_level):
    clear_scene()
    p_alb, p_nrm, p_rgh = tex_set(styles_dir, "cream_plaster")
    c_alb, c_nrm, c_rgh = tex_set(styles_dir, "copper_metal")
    w_alb, w_nrm, w_rgh = tex_set(styles_dir, "oak_wood")

    mat_steel = make_pbr_mat("ArmorSteel", p_alb, c_nrm, c_rgh, (0.80, 0.84, 0.90, 1.0), roughness=0.25, metallic=0.88, normal_strength=0.35)
    mat_cobalt = make_pbr_mat("ArmorCobalt", p_alb, p_nrm, p_rgh, (0.14, 0.32, 0.72, 1.0), roughness=0.34, metallic=0.66, normal_strength=0.45)
    mat_gold = make_pbr_mat("GoldTrim", c_alb, c_nrm, c_rgh, (0.95, 0.73, 0.24, 1.0), roughness=0.24, metallic=0.92, normal_strength=0.30)
    mat_cape = make_pbr_mat("CapeCrimson", p_alb, p_nrm, p_rgh, (0.64, 0.10, 0.13, 1.0), roughness=0.80, metallic=0.02, normal_strength=0.58)
    mat_leather = make_pbr_mat("Leather", w_alb, w_nrm, w_rgh, (0.32, 0.20, 0.11, 1.0), roughness=0.72, metallic=0.04, normal_strength=0.50)
    mat_visor = make_pbr_mat(
        "VisorGlow",
        base_color=(0.35, 0.88, 1.0, 1.0),
        roughness=0.14,
        metallic=0.10,
        emission_color=(0.24, 0.84, 1.0, 1.0),
        emission_strength=1.15,
    )

    parts = []

    # 1. Grounded sabatons, sculpted greaves, poleyns (knee cops), and cuisses (thighs)
    for side in (-1.0, 1.0):
        lx = side * 0.110
        # Sole / leather boot base grounded cleanly at z=0
        parts.append(add_beveled_box(f"BootSole_{side}", (0.118, 0.205, 0.046), (lx, -0.036, 0.023), mat_leather, bevel_width=0.014, segments=2, smooth=True))
        # Armored sabaton toe cap + ankle collar
        toe_pts = [
            (Vector((lx, 0.045, 0.046)), 0.056, 0.036),
            (Vector((lx, -0.035, 0.054)), 0.060, 0.038),
            (Vector((lx, -0.105, 0.040)), 0.052, 0.030),
            (Vector((lx, -0.136, 0.028)), 0.028, 0.018),
        ]
        parts.append(add_lofted_tube(f"Sabaton_{side}", toe_pts, mat_steel, segs=12, smooth=True))

        # Tapered steel greave + thigh cuisse
        leg_profile = [
            (0.062, 0.045),
            (0.072, 0.115),
            (0.080, 0.200),
            (0.072, 0.255),
            (0.082, 0.340),
            (0.088, 0.420),
        ]
        parts.append(add_lathe(f"LegArmor_{side}", leg_profile, mat_steel, segs=8, smooth=False, loc=(lx, 0.0, 0.0)))

        # Raised front shin keel ridge
        parts.append(add_beveled_box(f"ShinRidge_{side}", (0.022, 0.028, 0.155), (lx, -0.074, 0.155), mat_steel, bevel_width=0.006, segments=1, smooth=False))

        # Sculpted knee cop (poleyn) with gold rim
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.056, location=(lx, -0.068, 0.258))
        knee = bpy.context.active_object
        knee.scale = (0.95, 0.72, 0.88)
        bpy.ops.object.transform_apply(scale=True)
        assign_material(knee, mat_steel)
        set_smooth(knee, False)
        parts.append(knee)
        parts.append(add_beveled_box(f"KneeTrim_{side}", (0.116, 0.024, 0.018), (lx, -0.080, 0.258), mat_gold, bevel_width=0.005, segments=1, smooth=True))

    # 2. War-belt, gold buckle, hip studs, layered tassets, and front tabard
    parts.append(add_lathe("WarBelt", [(0.162, 0.382), (0.174, 0.415), (0.164, 0.448)], mat_leather, segs=22, smooth=True))
    parts.append(add_beveled_box("BeltBuckle", (0.088, 0.036, 0.068), (0.0, -0.170, 0.415), mat_gold, bevel_width=0.010, segments=2, smooth=True))
    for side in (-1.0, 1.0):
        # Overlapping curved tasset plates flanking the hips
        for ti in range(2):
            tw = 0.118 - ti * 0.012
            tz = 0.355 - ti * 0.062
            ty = -0.082 - ti * 0.010
            tx = side * (0.125 + ti * 0.010)
            parts.append(
                add_beveled_box(
                    f"Tasset_{side}_{ti}",
                    (tw, 0.024, 0.062),
                    (tx, ty, tz),
                    mat_cobalt,
                    bevel_width=0.007,
                    segments=1,
                    smooth=True,
                    rot=(-0.18, 0.0, -side * 0.38),
                )
            )
            parts.append(
                add_beveled_box(
                    f"TassetTrim_{side}_{ti}",
                    (tw + 0.008, 0.018, 0.014),
                    (tx, ty - 0.006, tz - 0.028),
                    mat_gold,
                    bevel_width=0.004,
                    segments=1,
                    smooth=True,
                    rot=(-0.18, 0.0, -side * 0.38),
                )
            )

    # Tapered front tabard banner with gold lower hem
    tab_pts = [
        (Vector((0.0, -0.155, 0.390)), 0.062, 0.014),
        (Vector((0.0, -0.165, 0.305)), 0.058, 0.013),
        (Vector((0.0, -0.172, 0.235)), 0.046, 0.012),
    ]
    parts.append(add_lofted_tube("FrontTabard", tab_pts, mat_cobalt, segs=10, smooth=True))
    parts.append(add_beveled_box("TabardHem", (0.094, 0.028, 0.016), (0.0, -0.172, 0.232), mat_gold, bevel_width=0.004, segments=1, smooth=True))

    # 3. Sculpted anatomical cuirass & gorget
    parts.extend(build_knight_cuirass(mat_steel, mat_cobalt, mat_gold))

    # 4. Layered 3-lame pauldrons, smooth articulated arms, couters & gauntlets
    for side in (-1.0, 1.0):
        parts.extend(build_layered_pauldron(side, mat_steel, mat_gold))

    # Left arm angled across front to grip the curved heater shield handle
    arm_l_pts = [
        (Vector((-0.205, 0.00, 0.625)), 0.058, 0.058),
        (Vector((-0.260, -0.025, 0.525)), 0.050, 0.050),
        (Vector((-0.272, -0.115, 0.468)), 0.044, 0.044),
        (Vector((-0.268, -0.152, 0.455)), 0.042, 0.042),
    ]
    parts.append(add_lofted_tube("Arm_L", arm_l_pts, mat_steel, segs=8, smooth=False))
    parts.append(add_beveled_box("Gauntlet_L", (0.072, 0.078, 0.072), (-0.268, -0.152, 0.455), mat_leather, bevel_width=0.018, segments=1, smooth=False))

    # Right arm reaching down-forward to hold the broadsword grip cleanly
    arm_r_pts = [
        (Vector((0.205, 0.00, 0.625)), 0.058, 0.058),
        (Vector((0.275, -0.030, 0.520)), 0.050, 0.050),
        (Vector((0.305, -0.105, 0.468)), 0.044, 0.044),
        (Vector((0.312, -0.128, 0.402)), 0.042, 0.042),
    ]
    parts.append(add_lofted_tube("Arm_R", arm_r_pts, mat_steel, segs=8, smooth=False))
    parts.append(add_beveled_box("Gauntlet_R", (0.074, 0.080, 0.072), (0.312, -0.128, 0.402), mat_leather, bevel_width=0.018, segments=1, smooth=False))

    # Gold cuff bands & elbow cops (couters)
    for sx, sy, sz in [(-0.265, -0.028, 0.525), (0.280, -0.032, 0.520)]:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.052, location=(sx, sy, sz))
        couter = bpy.context.active_object
        assign_material(couter, mat_gold)
        set_smooth(couter, False)
        parts.append(couter)

    # 5. Heroic visored helmet & flowing crimson plume
    parts.extend(build_knight_helmet(mat_steel, mat_gold, mat_cape, mat_visor))

    # 6. Tailored pleated crimson cape with gold bottom hem
    cape_bm = bmesh.new()
    rows = 6
    cols = 7
    grid = []
    for r in range(rows):
        t = r / (rows - 1)
        z = 0.718 - t * 0.60
        y_base = 0.095 + t * 0.185 + math.sin(t * math.pi) * 0.028
        half_w = 0.155 + t * 0.165
        row_vs = []
        for c in range(cols):
            u = (c / (cols - 1)) * 2.0 - 1.0
            pleat = math.cos(u * math.pi * 2.5) * (0.006 + 0.020 * t)
            row_vs.append(cape_bm.verts.new((u * half_w, y_base + pleat, z)))
        grid.append(row_vs)
    for r in range(rows - 1):
        for c in range(cols - 1):
            cape_bm.faces.new((grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]))
    bmesh.ops.solidify(cape_bm, geom=list(cape_bm.faces), thickness=0.020)
    bmesh.ops.recalc_face_normals(cape_bm, faces=cape_bm.faces)
    cape_me = bpy.data.meshes.new("Cape")
    cape_bm.to_mesh(cape_me)
    cape_bm.free()
    cape_obj = bpy.data.objects.new("Cape", cape_me)
    bpy.context.scene.collection.objects.link(cape_obj)
    assign_material(cape_obj, mat_cape)
    set_smooth(cape_obj, True)
    apply_box_uv(cape_obj, 1.8)
    parts.append(cape_obj)

    # Gold border along cape bottom hem
    hem_pts = []
    for c in range(cols):
        u = (c / (cols - 1)) * 2.0 - 1.0
        pleat = math.cos(u * math.pi * 2.5) * 0.026
        hem_pts.append((Vector((u * 0.320, 0.280 + pleat, 0.118)), 0.011, 0.012))
    parts.append(add_lofted_tube("CapeGoldHem", hem_pts, mat_gold, segs=6, smooth=True))

    # 7. Curved heater shield & 8. Diamond-section broadsword
    parts.extend(build_curved_heater_shield(mat_cobalt, mat_gold, mat_leather))
    parts.extend(build_broadsword(mat_steel, mat_gold, mat_leather))

    knight = join_objects(parts, "Knight")
    set_smooth(knight, False)
    ground_and_center_x_y(knight, min_z=0.0)
    export_glb(os.path.join(out_dir, "knight.glb"), webp_quality, draco_level)


def retexture_existing_glb(base_glb_path, out_path, material_factory, webp_quality, draco_level, uv_scale=1.25):
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=base_glb_path)
    orig_mats = {}
    for mat in list(bpy.data.materials):
        base_name = mat.name.split(".")[0]
        orig_mats[mat] = base_name
        mat.name = f"__orig_{base_name}"
    material_map = material_factory()
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes found in {base_glb_path}")
    for obj in meshes:
        apply_box_uv(obj, scale=uv_scale)
        for slot in obj.material_slots:
            if not slot.material:
                continue
            mat_name = orig_mats.get(slot.material, slot.material.name.split(".")[0])
            replacement = material_map.get(mat_name)
            if replacement is not None:
                slot.material = replacement
    for mat in list(orig_mats.keys()):
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    export_glb(out_path, webp_quality, draco_level)


def build_stone_block(styles_dir, out_dir, webp_quality, draco_level, base_glb=""):
    p_alb, p_nrm, p_rgh = tex_set(styles_dir, "cream_plaster")
    c_alb, c_nrm, c_rgh = tex_set(styles_dir, "copper_metal")

    def make_mats():
        return {
            "StoneMain": make_pbr_mat("StoneMain", p_alb, p_nrm, p_rgh, (0.52, 0.55, 0.62, 1.0), roughness=0.78, metallic=0.04, normal_strength=0.72),
            "StoneTrim": make_pbr_mat("StoneTrim", p_alb, p_nrm, p_rgh, (0.36, 0.39, 0.46, 1.0), roughness=0.68, metallic=0.08, normal_strength=0.62),
            "IronRivet": make_pbr_mat("IronRivet", p_alb, c_nrm, c_rgh, (0.38, 0.41, 0.48, 1.0), roughness=0.36, metallic=0.86, normal_strength=0.38),
            "RuneInlay": make_pbr_mat(
                "RuneInlay",
                base_color=(0.30, 0.78, 1.0, 1.0),
                roughness=0.22,
                metallic=0.1,
                emission_color=(0.24, 0.74, 1.0, 1.0),
                emission_strength=0.75,
            ),
        }

    if base_glb and os.path.exists(base_glb):
        retexture_existing_glb(
            base_glb,
            os.path.join(out_dir, "stone_block.glb"),
            make_mats,
            webp_quality,
            draco_level,
            uv_scale=1.25,
        )
        return

    clear_scene()
    mats = make_mats()
    mat_main = mats["StoneMain"]
    mat_trim = mats["StoneTrim"]
    mat_rivet = mats["IronRivet"]
    mat_rune = mats["RuneInlay"]

    parts = []
    # Main chamfered core block
    parts.append(add_beveled_box("Core", (0.86, 0.86, 0.86), (0.0, 0.0, 0.45), mat_main, bevel_width=0.045, segments=2))
    # Top & bottom beveled frame collars
    parts.append(add_beveled_box("BaseTrim", (0.93, 0.93, 0.12), (0.0, 0.0, 0.06), mat_trim, bevel_width=0.024, segments=2))
    parts.append(add_beveled_box("TopTrim", (0.93, 0.93, 0.12), (0.0, 0.0, 0.85), mat_trim, bevel_width=0.024, segments=2))

    # Corner iron brackets + rivets
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            parts.append(add_beveled_box(f"Bracket_{sx}_{sy}", (0.11, 0.11, 0.78), (sx * 0.40, sy * 0.40, 0.45), mat_rivet, bevel_width=0.014, segments=1))
            for rz in (0.18, 0.45, 0.72):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.022, location=(sx * 0.455, sy * 0.40, rz))
                r = bpy.context.active_object
                assign_material(r, mat_rivet)
                set_smooth(r, True)
                parts.append(r)

    # Recessed glowing rune cross inlays on all 4 sides + top
    for rot_z in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
        x = math.sin(rot_z) * 0.435
        y = -math.cos(rot_z) * 0.435
        parts.append(add_beveled_box(f"RuneV_{rot_z:.1f}", (0.055, 0.022, 0.34), (x, y, 0.45), mat_rune, bevel_width=0.004, segments=1, rot=(0.0, 0.0, rot_z)))
        parts.append(add_beveled_box(f"RuneH_{rot_z:.1f}", (0.28, 0.022, 0.055), (x, y, 0.45), mat_rune, bevel_width=0.004, segments=1, rot=(0.0, 0.0, rot_z)))
    parts.append(add_beveled_box("TopRune", (0.28, 0.28, 0.025), (0.0, 0.0, 0.905), mat_rune, bevel_width=0.006, segments=1, rot=(0.0, 0.0, math.pi / 4.0)))

    block = join_objects(parts, "StoneBlock")
    ground_and_center_x_y(block, min_z=0.0)
    export_glb(os.path.join(out_dir, "stone_block.glb"), webp_quality, draco_level)


def build_wall_block(styles_dir, out_dir, webp_quality, draco_level, base_glb=""):
    p_alb, p_nrm, p_rgh = tex_set(styles_dir, "cream_plaster")

    def make_mats():
        return {
            "WallStone": make_pbr_mat("WallStone", p_alb, p_nrm, p_rgh, (0.38, 0.41, 0.48, 1.0), roughness=0.84, metallic=0.03, normal_strength=0.78),
            "WallCap": make_pbr_mat("WallCap", p_alb, p_nrm, p_rgh, (0.48, 0.51, 0.58, 1.0), roughness=0.72, metallic=0.05, normal_strength=0.6),
        }

    if base_glb and os.path.exists(base_glb):
        retexture_existing_glb(
            base_glb,
            os.path.join(out_dir, "wall_block.glb"),
            make_mats,
            webp_quality,
            draco_level,
            uv_scale=1.25,
        )
        return

    clear_scene()
    mats = make_mats()
    mat_wall = mats["WallStone"]
    mat_cap = mats["WallCap"]

    parts = []
    # Base plinth
    parts.append(add_beveled_box("WallBase", (1.01, 1.01, 0.16), (0.0, 0.0, 0.08), mat_cap, bevel_width=0.024, segments=2))
    # Ashlar stacked courses with subtle offsets
    course_specs = [
        (0.95, 0.95, 0.30, 0.30),
        (0.94, 0.94, 0.30, 0.59),
        (0.96, 0.96, 0.29, 0.87),
    ]
    for idx, (sx, sy, sz, cz) in enumerate(course_specs):
        parts.append(add_beveled_box(f"Course_{idx}", (sx, sy, sz), (0.0, 0.0, cz), mat_wall, bevel_width=0.028, segments=2))
    # Beveled coping cap
    parts.append(add_beveled_box("WallCapTop", (1.01, 1.01, 0.17), (0.0, 0.0, 1.095), mat_cap, bevel_width=0.03, segments=2))

    wall = join_objects(parts, "WallBlock")
    ground_and_center_x_y(wall, min_z=0.0)
    export_glb(os.path.join(out_dir, "wall_block.glb"), webp_quality, draco_level)


def build_obsidian_pillar(styles_dir, out_dir, webp_quality, draco_level):
    clear_scene()
    p_alb, p_nrm, p_rgh = tex_set(styles_dir, "cream_plaster")
    c_alb, c_nrm, c_rgh = tex_set(styles_dir, "copper_metal")

    mat_obs = make_pbr_mat("Obsidian", p_alb, p_nrm, p_rgh, (0.14, 0.16, 0.24, 1.0), roughness=0.34, metallic=0.28, normal_strength=0.65)
    mat_trim = make_pbr_mat("PillarTrim", p_alb, c_nrm, c_rgh, (0.52, 0.56, 0.66, 1.0), roughness=0.36, metallic=0.78, normal_strength=0.35)
    mat_rune = make_pbr_mat(
        "RuneGlow",
        base_color=(0.45, 0.62, 1.0, 1.0),
        roughness=0.18,
        metallic=0.1,
        emission_color=(0.42, 0.58, 1.0, 1.0),
        emission_strength=1.35,
    )

    parts = []
    # Stepped octagonal plinth base
    parts.append(add_lathe("Plinth", [(0.445, 0.0), (0.445, 0.14), (0.39, 0.22), (0.34, 0.24)], mat_trim, segs=8, smooth=False))
    # Fluted faceted obsidian shaft
    shaft_profile = [
        (0.30, 0.22),
        (0.31, 0.40),
        (0.27, 0.85),
        (0.30, 1.28),
        (0.28, 1.40),
    ]
    shaft = add_lathe("Shaft", shaft_profile, mat_obs, segs=10, smooth=False)
    apply_facet_noise(shaft, amp=0.012, freq=5.2, seed_offset=(1.5, 0.8, 3.0))
    parts.append(shaft)
    # Crown capital
    parts.append(add_lathe("Crown", [(0.29, 1.38), (0.42, 1.48), (0.445, 1.56), (0.41, 1.66), (0.0, 1.68)], mat_trim, segs=8, smooth=False))

    # Carved metallic collar bands
    for bz in (0.42, 1.26):
        bpy.ops.mesh.primitive_torus_add(major_segments=12, minor_segments=6, major_radius=0.305, minor_radius=0.025, location=(0.0, 0.0, bz))
        band = bpy.context.active_object
        assign_material(band, mat_trim)
        set_smooth(band, False)
        parts.append(band)

    # Four glowing rune strips inset around the shaft
    for rot_z in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
        x = math.sin(rot_z) * 0.295
        y = -math.cos(rot_z) * 0.295
        parts.append(add_beveled_box(f"RuneStrip_{rot_z:.1f}", (0.055, 0.028, 0.68), (x, y, 0.84), mat_rune, bevel_width=0.005, segments=1, smooth=False, rot=(0.0, 0.0, rot_z)))

    pillar = join_objects(parts, "ObsidianPillar")
    set_smooth(pillar, False)
    ground_and_center_x_y(pillar, min_z=0.0)
    export_glb(os.path.join(out_dir, "obsidian_pillar.glb"), webp_quality, draco_level)


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    builders = {
        "dragon": build_dragon,
        "knight": build_knight,
        "stone_block": build_stone_block,
        "wall_block": build_wall_block,
        "obsidian_pillar": build_obsidian_pillar,
    }
    targets = list(builders.keys()) if args.only == "all" else [args.only]
    for name in targets:
        if name == "stone_block":
            build_stone_block(args.styles_dir, out_dir, args.webp_quality, args.draco_level, args.base_stone_glb)
        elif name == "wall_block":
            build_wall_block(args.styles_dir, out_dir, args.webp_quality, args.draco_level, args.base_wall_glb)
        else:
            builders[name](args.styles_dir, out_dir, args.webp_quality, args.draco_level)
    print("DRAGON_TRAP_ASSETS_COMPLETE")


if __name__ == "__main__":
    main()
