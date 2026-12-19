"""Blender Python script to build the 2-floor shopping mall 3D architectural model
(`星悦广场`, 36m x 28m) matching `scenes.py` (including the 2F escalator cutout hole,
2F blind-zone staggered baffle wall, M08 near-edge occlusion column, unified 1F service desk
and shops), place all 12 security cameras, save `local/mall_scene.blend`, render empty-room
views to `local/renders/m01_render.png` .. `m12_render.png`, and verify Blender camera
projections against `scenes.py`.

Run headlessly:
    blender --background --python "数据集生成研究/商场走失/build_mall_blender.py"
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scenes import BUILDING, CAMERAS, RENDER_HEIGHT, RENDER_WIDTH, SENSOR_WIDTH_MM, TRAJECTORIES, interp_trajectory, project_point


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(
    name: str,
    rgba: tuple[float, float, float, float],
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def make_tiled_floor_material(name: str, color_a, color_b, scale: float = 24.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.35

    tex_coord = nodes.new("ShaderNodeTexCoord")
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = scale
    checker.inputs["Color1"].default_value = color_a
    checker.inputs["Color2"].default_value = color_b

    links.new(tex_coord.outputs["Object"], checker.inputs["Vector"])
    links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add_box(
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    mat: bpy.types.Material,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    cz = (z0 + z1) / 2.0
    sx = abs(x1 - x0) / 2.0
    sy = abs(y1 - y0) / 2.0
    sz = abs(z1 - z0) / 2.0
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def add_area_light(
    name: str,
    loc: tuple[float, float, float],
    energy: float,
    size_x: float,
    size_y: float,
    collection: bpy.types.Collection,
    color=(1.0, 0.98, 0.94),
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name=name, type="AREA")
    light_data.energy = energy
    light_data.shape = "RECTANGLE"
    light_data.size = size_x
    light_data.size_y = size_y
    light_data.color = color
    obj = bpy.data.objects.new(name=name, object_data=light_data)
    obj.location = loc
    collection.objects.link(obj)
    return obj


def build_mall() -> None:
    scene = bpy.context.scene
    root_col = scene.collection

    arch_col = bpy.data.collections.new("Architecture")
    props_col = bpy.data.collections.new("Props_Signage")
    lights_col = bpy.data.collections.new("Lighting")
    cams_col = bpy.data.collections.new("SecurityCameras")
    for c in (arch_col, props_col, lights_col, cams_col):
        root_col.children.link(c)

    # Materials
    m_floor1 = make_tiled_floor_material(
        "Floor_1F_Tile", (0.74, 0.72, 0.68, 1.0), (0.64, 0.62, 0.58, 1.0), scale=24.0
    )
    m_floor2 = make_tiled_floor_material(
        "Floor_2F_Tile", (0.72, 0.71, 0.69, 1.0), (0.62, 0.61, 0.59, 1.0), scale=24.0
    )
    m_wall = make_material("Wall_WarmWhite", (0.80, 0.79, 0.76, 1.0), roughness=0.80)
    m_ceiling = make_material("Ceiling_LightGray", (0.84, 0.84, 0.86, 1.0), roughness=0.85)
    m_pillar = make_material("Column_Stone", (0.62, 0.60, 0.57, 1.0), roughness=0.58)
    m_glass = make_material("Glass_Balustrade", (0.70, 0.86, 0.94, 1.0), roughness=0.10, alpha=0.35)
    m_metal = make_material("Brushed_Steel", (0.62, 0.65, 0.68, 1.0), roughness=0.30, metallic=0.85)
    m_dark_metal = make_material("Dark_Frame", (0.18, 0.20, 0.23, 1.0), roughness=0.35, metallic=0.65)
    m_step = make_material("Escalator_Step", (0.30, 0.32, 0.35, 1.0), roughness=0.50, metallic=0.45)
    m_truss = make_material("Escalator_Truss", (0.42, 0.44, 0.47, 1.0), roughness=0.40, metallic=0.70)
    m_walnut = make_material("Desk_Walnut", (0.42, 0.26, 0.16, 1.0), roughness=0.52)
    m_oak = make_material("Warm_Oak", (0.68, 0.50, 0.32, 1.0), roughness=0.55)
    m_shop_warm = make_material("Shop_WarmBeige", (0.86, 0.78, 0.68, 1.0), roughness=0.60)
    m_shop_mint = make_material("Shop_Mint", (0.68, 0.82, 0.78, 1.0), roughness=0.60)
    m_shop_blue = make_material("Shop_Blue", (0.36, 0.54, 0.72, 1.0), roughness=0.52)
    m_kids_orange = make_material("Kids_Orange", (0.92, 0.48, 0.16, 1.0), roughness=0.45)
    m_kids_yellow = make_material("Kids_Yellow", (0.95, 0.78, 0.20, 1.0), roughness=0.45)
    m_kids_teal = make_material("Kids_Teal", (0.18, 0.68, 0.66, 1.0), roughness=0.45)
    m_restroom_sign = make_material("Sign_Blue", (0.14, 0.36, 0.66, 1.0), roughness=0.35, emission=0.45)
    m_light_strip = make_material("Light_Strip", (1.0, 0.98, 0.94, 1.0), roughness=0.20, emission=1.2)
    m_cam_body = make_material("Camera_Body", (0.12, 0.12, 0.14, 1.0), roughness=0.30, metallic=0.40)

    z1 = BUILDING["floor1_z"]
    c1 = BUILDING["floor1_ceiling_z"]
    z2 = BUILDING["floor2_z"]
    c2 = BUILDING["floor2_ceiling_z"]
    sky = BUILDING["skylight_z"]
    at = BUILDING["atrium"]
    well = BUILDING["escalator_well_2f"]

    # -------------------------------------------------------------------------
    # 1. Floor Slabs (with BOTH 2F Atrium Void AND 2F Escalator Cutout Hole!)
    # -------------------------------------------------------------------------
    add_box("Floor_1F", -18.0, 18.0, -14.0, 14.0, -0.3, z1, m_floor1, arch_col)

    # 8 non-overlapping rectangles around Atrium [-6,6]x[-4,4] & Escalator Well [6.6,9.8]x[-10,-1]
    add_box("Floor_2F_North", -18.0, 18.0, at["y1"], 14.0, c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_West", -18.0, at["x0"], at["y0"], at["y1"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_South_Far", -18.0, 18.0, -14.0, well["y0"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_South_West", -18.0, well["x0"], well["y0"], at["y0"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_South_East", well["x1"], 18.0, well["y0"], at["y0"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_East_North", at["x1"], 18.0, well["y1"], at["y1"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_East_StripW", at["x1"], well["x0"], at["y0"], well["y1"], c1, z2, m_floor2, arch_col)
    add_box("Floor_2F_East_Side", well["x1"], 18.0, at["y0"], well["y1"], c1, z2, m_floor2, arch_col)

    # 2F ceiling around atrium + skylight above atrium
    add_box("Ceiling_2F_South", -18.0, 18.0, -14.0, at["y0"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_North", -18.0, 18.0, at["y1"], 14.0, c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_West", -18.0, at["x0"], at["y0"], at["y1"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_East", at["x1"], 18.0, at["y0"], at["y1"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Skylight_Roof", at["x0"] - 0.5, at["x1"] + 0.5, at["y0"] - 0.5, at["y1"] + 0.5, sky, sky + 0.2, m_glass, arch_col)
    for bx in (-4.0, 0.0, 4.0):
        add_box(f"Skylight_Beam_{bx}", bx - 0.10, bx + 0.10, at["y0"], at["y1"], sky - 0.22, sky, m_dark_metal, arch_col)

    # Outer perimeter walls (1F + 2F)
    # South wall with wide automatic sliding entrance doors X in [-2.8, 2.8] (open center leaf X in [-1.4, 1.4])
    add_box("Wall_South_W", -18.0, -2.8, -14.3, -14.0, z1, c2, m_wall, arch_col)
    add_box("Wall_South_E", 2.8, 18.0, -14.3, -14.0, z1, c2, m_wall, arch_col)
    add_box("Wall_South_DoorHeader", -2.8, 2.8, -14.3, -14.0, 3.0, c2, m_wall, arch_col)
    add_box("MainDoor_Glass", -2.8, 2.8, -14.08, -14.02, z1, 3.0, m_glass, arch_col)
    for dx in (-2.8, -1.4, 1.4, 2.8):
        add_box(f"MainDoor_Mullion_{dx}", dx - 0.05, dx + 0.05, -14.12, -13.98, z1, 3.0, m_dark_metal, arch_col)

    add_box("Wall_North", -18.0, 18.0, 14.0, 14.3, z1, c2, m_wall, arch_col)
    add_box("Wall_West", -18.3, -18.0, -14.0, 14.0, z1, c2, m_wall, arch_col)

    # East wall with metro corridor glass doors Y in [-2.0, 2.0] on 1F
    add_box("Wall_East_S", 18.0, 18.3, -14.0, -2.0, z1, c2, m_wall, arch_col)
    add_box("Wall_East_N", 18.0, 18.3, 2.0, 14.0, z1, c2, m_wall, arch_col)
    add_box("Wall_East_DoorHeader", 18.0, 18.3, -2.0, 2.0, 2.9, c2, m_wall, arch_col)
    add_box("EastDoor_Glass", 18.02, 18.08, -2.0, 2.0, z1, 2.9, m_glass, arch_col)
    for dy in (-2.0, -0.7, 0.7, 2.0):
        add_box(f"EastDoor_Mullion_{dy}", 17.98, 18.12, dy - 0.05, dy + 0.05, z1, 2.9, m_dark_metal, arch_col)

    # -------------------------------------------------------------------------
    # 2. Structural Columns & 2F Glass Balustrades (Atrium + Escalator Cutout)
    # -------------------------------------------------------------------------
    for cx in (at["x0"], at["x1"]):
        for cy in (at["y0"], at["y1"]):
            add_box(f"Atrium_Col_{cx}_{cy}", cx - 0.35, cx + 0.35, cy - 0.35, cy + 0.35, z1, c2, m_pillar, arch_col)

    # M08 2F South Corridor Near-Edge Occlusion Column
    p8 = BUILDING["m08_occlusion_pillar"]
    add_box("Col_2F_M08_Occlusion", p8["x0"], p8["x1"], p8["y0"], p8["y1"], p8["z0"], p8["z1"], m_pillar, arch_col)

    # 2F Atrium Glass Balustrades (height 1.1m)
    for name, x0, x1, y0, y1 in (
        ("Balustrade_Atrium_S", at["x0"], at["x1"], at["y0"] - 0.05, at["y0"] + 0.05),
        ("Balustrade_Atrium_N", at["x0"], at["x1"], at["y1"] - 0.05, at["y1"] + 0.05),
        ("Balustrade_Atrium_W", at["x0"] - 0.05, at["x0"] + 0.05, at["y0"], at["y1"]),
        ("Balustrade_Atrium_E", at["x1"] - 0.05, at["x1"] + 0.05, at["y0"], at["y1"]),
        # 2F Escalator Cutout Hole Safety Glass Balustrades (West, East, North; South Y=-10.0 open for comb plate!)
        ("Balustrade_EscWell_W", well["x0"] - 0.05, well["x0"] + 0.05, well["y0"], well["y1"]),
        ("Balustrade_EscWell_E", well["x1"] - 0.05, well["x1"] + 0.05, well["y0"], well["y1"]),
        ("Balustrade_EscWell_N", well["x0"], well["x1"], well["y1"] - 0.05, well["y1"] + 0.05),
    ):
        add_box(name, x0, x1, y0, y1, z2, z2 + 1.05, m_glass, arch_col)
        add_box(name + "_Rail", x0 - 0.04, x1 + 0.04, y0 - 0.04, y1 + 0.04, z2 + 1.05, z2 + 1.12, m_metal, arch_col)

    # -------------------------------------------------------------------------
    # 3. 1F Unified Service Desk, Shops, West Elevator Lobby & Promo Rack
    # -------------------------------------------------------------------------
    # 1F Southwest Boutique Fashion Shop (X in [-18,-9.5], Y in [-14,-4.5])
    add_box("Shop1F_SW_WallE", -9.7, -9.5, -14.0, -9.8, z1, c1, m_shop_warm, arch_col)
    add_box("Shop1F_SW_WindowE", -9.62, -9.54, -9.8, -4.8, z1, 2.9, m_glass, arch_col)
    add_box("Shop1F_SW_HeaderE", -9.7, -9.5, -9.8, -4.5, 2.9, c1, m_dark_metal, arch_col)
    add_box("Shop1F_SW_WallN", -18.0, -9.5, -4.7, -4.5, z1, c1, m_shop_warm, arch_col)
    # Promotional folding-clothes table + rack outside SW boutique (where Mother G pauses at M02)
    pr = BUILDING["promo_rack"]
    add_box("Promo_Rack_Base", pr["x0"], pr["x1"], pr["y0"], pr["y1"], z1, 0.85, m_oak, props_col)
    add_box("Promo_Rack_PostL", pr["x0"] + 0.06, pr["x0"] + 0.12, (pr["y0"] + pr["y1"]) / 2 - 0.03, (pr["y0"] + pr["y1"]) / 2 + 0.03, 0.85, 1.38, m_metal, props_col)
    add_box("Promo_Rack_PostR", pr["x1"] - 0.12, pr["x1"] - 0.06, (pr["y0"] + pr["y1"]) / 2 - 0.03, (pr["y0"] + pr["y1"]) / 2 + 0.03, 0.85, 1.38, m_metal, props_col)
    add_box("Promo_Rack_Bar", pr["x0"] + 0.06, pr["x1"] - 0.06, (pr["y0"] + pr["y1"]) / 2 - 0.03, (pr["y0"] + pr["y1"]) / 2 + 0.03, 1.34, 1.40, m_metal, props_col)

    # 1F Southeast Cafe & Bakery (X in [10.5, 18.0], Y in [-14.0, -2.5])
    add_box("Shop1F_SE_WallW", 10.5, 10.7, -14.0, -2.5, z1, c1, m_shop_mint, arch_col)
    add_box("Shop1F_SE_WallN", 10.5, 18.0, -2.7, -2.5, z1, c1, m_wall, arch_col)
    # 1F Northeast Bookstore (X in [10.5, 18.0], Y in [2.5, 14.0])
    add_box("Shop1F_NE_WallW", 10.5, 10.7, 2.5, 14.0, z1, c1, m_shop_warm, arch_col)
    add_box("Shop1F_NE_WallS", 10.5, 18.0, 2.5, 2.7, z1, c1, m_wall, arch_col)
    # 1F Northwest Lifestyle / Supermarket (X in [-18.0, -10.5], Y in [3.5, 14.0])
    add_box("Shop1F_NW_WallE", -10.7, -10.5, 3.5, 14.0, z1, c1, m_shop_blue, arch_col)
    add_box("Shop1F_NW_WallS", -18.0, -10.5, 3.5, 3.7, z1, c1, m_wall, arch_col)

    # Unified 1F Service Desk: single clean rectangular walnut counter + white top (NO U-shape)
    sd = BUILDING["service_desk"]
    add_box("ServiceDesk_Body", sd["x0"], sd["x1"], sd["y0"], sd["y1"], z1, 1.00, m_walnut, props_col)
    add_box("ServiceDesk_Top", sd["x0"] - 0.08, sd["x1"] + 0.08, sd["y0"] - 0.08, sd["y1"] + 0.08, 1.00, sd["z1"], m_wall, props_col)
    add_box("ServiceDesk_SignPlaque", sd["x0"] + 0.65, sd["x1"] - 0.65, sd["y1"] - 0.02, sd["y1"] + 0.04, 0.45, 0.72, m_metal, props_col)
    add_box("ServiceDesk_Monitor", sd["x0"] + 1.05, sd["x0"] + 1.55, sd["y0"] + 0.45, sd["y0"] + 0.55, 1.05, 1.38, m_dark_metal, props_col)

    # 1F & 2F West Elevator Lobby (X in [-16.5, -10.5], Y in [-3.5, 3.5])
    for fl_name, fl_z, ceil_z in (("1F", z1, c1), ("2F", z2, c2)):
        add_box(f"ElevLobby_{fl_name}_BackWall", -16.8, -16.5, -3.5, 3.5, fl_z, ceil_z, m_pillar, arch_col)
        add_box(f"ElevLobby_{fl_name}_WallS", -16.5, -10.5, -3.7, -3.5, fl_z, ceil_z, m_wall, arch_col)
        add_box(f"ElevLobby_{fl_name}_WallN", -16.5, -10.5, 3.5, 3.7, fl_z, ceil_z, m_wall, arch_col)
        for idx, elev in enumerate(BUILDING["elevators"], 1):
            ey = elev["y"]
            hw = elev["width"] / 2.0
            add_box(f"Elev_{fl_name}_{idx}_DoorL", -16.48, -16.40, ey - hw, ey - 0.02, fl_z, fl_z + elev["height"], m_metal, props_col)
            add_box(f"Elev_{fl_name}_{idx}_DoorR", -16.48, -16.40, ey + 0.02, ey + hw, fl_z, fl_z + elev["height"], m_metal, props_col)
            add_box(f"Elev_{fl_name}_{idx}_Frame", -16.52, -16.36, ey - hw - 0.12, ey + hw + 0.12, fl_z + elev["height"], fl_z + elev["height"] + 0.24, m_dark_metal, props_col)

    # -------------------------------------------------------------------------
    # 4. Escalators (1F -> 2F Up & Down rising cleanly through 2F Cutout Hole!)
    # -------------------------------------------------------------------------
    esc_up = BUILDING["escalator_up"]
    esc_dn = BUILDING["escalator_down"]
    y_start, y_end = esc_up["y_start"], esc_up["y_end"]
    # Steel comb-plate floor decks at 1F bottom and 2F top
    add_box("Escalator_1F_CombPlate", well["x0"] + 0.1, well["x1"] - 0.1, y_start, y_start + 0.85, z1, z1 + 0.04, m_metal, props_col)
    add_box("Escalator_2F_CombPlate", well["x0"] + 0.1, well["x1"] - 0.1, y_end - 0.85, y_end, z2, z2 + 0.04, m_metal, props_col)

    for esc_name, x_c in (("Escalator_Up", esc_up["x_center"]), ("Escalator_Down", esc_dn["x_center"])):
        steps = 24
        for i in range(steps):
            t0 = i / steps
            t1 = (i + 1) / steps
            ys = y_start + (y_end - y_start) * t0
            ye = y_start + (y_end - y_start) * t1
            zs = z1 + (z2 - z1) * t0
            # Step tread surface sits cleanly at zs (0.0 -> 4.60), flush below rider foot envelope
            add_box(f"{esc_name}_Step_{i:02d}", x_c - 0.55, x_c + 0.55, min(ys, ye), max(ys, ye), zs - 0.22, zs, m_step, props_col)

        # Inclined truss soffit cleanly below steps
        p0_t = Vector((x_c, y_start, z1 - 0.45))
        p1_t = Vector((x_c, y_end, z2 - 0.45))
        mid_t = (p0_t + p1_t) * 0.5
        vec_t = p1_t - p0_t
        len_t = vec_t.length
        ang_x = math.atan2(vec_t.z, -vec_t.y)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid_t)
        truss = bpy.context.active_object
        truss.name = f"{esc_name}_Truss"
        truss.scale = (1.30, len_t, 0.40)
        truss.rotation_euler = (-ang_x, 0.0, 0.0)
        truss.data.materials.append(m_truss)
        for col in list(truss.users_collection):
            col.objects.unlink(truss)
        props_col.objects.link(truss)

        # Side glass balustrades & black handrails along slope + flat entry/exit returns
        for side in (-0.60, 0.60):
            p0 = Vector((x_c + side, y_start, z1 + 0.52))
            p1 = Vector((x_c + side, y_end, z2 + 0.52))
            mid = (p0 + p1) * 0.5
            vec = p1 - p0
            length = vec.length
            angle_x = math.atan2(vec.z, -vec.y)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid)
            rail = bpy.context.active_object
            rail.name = f"{esc_name}_Balustrade_{side:+.2f}"
            rail.scale = (0.07, length, 0.96)
            rail.rotation_euler = (-angle_x, 0.0, 0.0)
            rail.data.materials.append(m_glass)
            for col in list(rail.users_collection):
                col.objects.unlink(rail)
            props_col.objects.link(rail)

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid + Vector((0, 0, 0.50)))
            hand = bpy.context.active_object
            hand.name = f"{esc_name}_Handrail_{side:+.2f}"
            hand.scale = (0.11, length, 0.08)
            hand.rotation_euler = (-angle_x, 0.0, 0.0)
            hand.data.materials.append(m_dark_metal)
            for col in list(hand.users_collection):
                col.objects.unlink(hand)
            props_col.objects.link(hand)

            # Horizontal newel returns at 1F bottom and 2F top
            add_box(f"{esc_name}_Newel1F_{side:+.2f}", x_c + side - 0.05, x_c + side + 0.05, y_start, y_start + 0.65, z1, z1 + 0.98, m_dark_metal, props_col)
            add_box(f"{esc_name}_Newel2F_{side:+.2f}", x_c + side - 0.05, x_c + side + 0.05, y_end - 0.65, y_end, z2, z2 + 0.98, m_dark_metal, props_col)

    # -------------------------------------------------------------------------
    # 5. 2F Corridors, Dining/Baby Shops, Blind-Zone Baffle & Kids Zone Arch
    # -------------------------------------------------------------------------
    # 2F South Shops wall (Dining & Baby/Lifestyle, Y = -9.8, ends at X = +3.0 leaving SE landing open)
    add_box("Shop2F_South_Wall", -10.5, 3.0, -10.0, -9.8, z2, c2, m_shop_warm, arch_col)
    add_box("Shop2F_South_Win", -8.0, 2.2, -9.86, -9.76, z2 + 0.4, z2 + 2.8, m_glass, arch_col)
    add_box("Shop2F_SE_WallW", 10.5, 10.7, -14.0, -4.0, z2, c2, m_shop_mint, arch_col)

    # 2F West corridor outer walls (X = -10.5, south and north of elevator lobby)
    add_box("Shop2F_West_S", -10.7, -10.5, -10.0, -3.5, z2, c2, m_wall, arch_col)
    add_box("Shop2F_West_N", -10.7, -10.5, 3.5, 13.2, z2, c2, m_shop_warm, arch_col)
    add_box("Shop2F_WestN_Win", -10.6, -10.48, 4.2, 8.2, z2 + 0.4, z2 + 2.7, m_glass, arch_col)

    # 2F North Corridor (M10 Restroom Corridor -> Blind Zone w/ Baffle -> M12 Kids Corridor)
    bz = BUILDING["blind_zone_2f"]
    bf = bz["baffle_wall"]
    ka = BUILDING["kids_zone_arch_2f"]

    # Continuous North & South walls of 2F North Corridor
    add_box("North2F_WallN_W", -10.5, bz["x0"], 13.0, 13.2, z2, c2, m_wall, arch_col)
    add_box("North2F_WallN_E", bz["x1"], ka["x"], 13.0, 13.2, z2, c2, m_wall, arch_col)
    add_box("North2F_WallS", -6.0, ka["x"], 8.3, 8.5, z2, c2, m_wall, arch_col)

    # Blind-zone West Partition (X = -3.5, doorway Y in [11.0, 12.8])
    add_box("Blind2F_WestPartS", bz["x0"] - 0.1, bz["x0"] + 0.1, 8.5, bz["west_door_y"][0], z2, c2, m_wall, arch_col)
    add_box("Blind2F_WestPartN", bz["x0"] - 0.1, bz["x0"] + 0.1, bz["west_door_y"][1], 13.2, z2, c2, m_wall, arch_col)
    add_box("Blind2F_WestHeader", bz["x0"] - 0.1, bz["x0"] + 0.1, bz["west_door_y"][0], bz["west_door_y"][1], z2 + 2.5, c2, m_wall, arch_col)
    add_box("Restroom2F_Sign", bz["x0"] - 0.2, bz["x0"] - 0.1, 11.2, 12.6, z2 + 2.65, z2 + 3.05, m_restroom_sign, props_col)

    # Central Opaque Staggered Baffle Wall inside Blind Zone (X = 0.0, Y in [10.5, 14.0]) -> BLOCKS M10 <-> M12 LOS!
    add_box("Blind2F_BaffleWall", bf["x0"], bf["x1"], bf["y0"], bf["y1"], bf["z0"], bf["z1"], m_wall, arch_col)

    # Blind-zone East Partition (X = +3.5, doorway Y in [11.0, 12.8])
    add_box("Blind2F_EastPartS", bz["x1"] - 0.1, bz["x1"] + 0.1, 8.5, bz["east_door_y"][0], z2, c2, m_wall, arch_col)
    add_box("Blind2F_EastPartN", bz["x1"] - 0.1, bz["x1"] + 0.1, bz["east_door_y"][1], 13.2, z2, c2, m_wall, arch_col)
    add_box("Blind2F_EastHeader", bz["x1"] - 0.1, bz["x1"] + 0.1, bz["east_door_y"][0], bz["east_door_y"][1], z2 + 2.5, c2, m_wall, arch_col)

    # 2F Kids Play Zone Colorful Archway at X = 11.5, opening Y in [9.5, 12.2]
    add_box("KidsZone_WallS", ka["x"], ka["x"] + 0.3, 8.5, ka["door_y"][0], z2, c2, m_kids_yellow, props_col)
    add_box("KidsZone_WallN", ka["x"], ka["x"] + 0.3, ka["door_y"][1], 13.2, z2, c2, m_kids_teal, props_col)
    add_box("KidsZone_ArchTop", ka["x"] - 0.08, ka["x"] + 0.38, ka["door_y"][0] - 0.2, ka["door_y"][1] + 0.2, z2 + 2.4, z2 + 3.3, m_kids_orange, props_col)
    add_box("KidsZone_Mat", ka["x"] + 0.3, 18.0, 8.5, 13.2, z2, z2 + 0.05, m_kids_yellow, props_col)

    # Decorative ceiling light strips (strictly under solid floor/ceiling slabs; NEVER cross escalator well or atrium void)
    light_strips_1f = [
        ("LightStrip_1F_-11.0", -9.0, 9.0, -11.0),                 # under Floor_2F_South_Far
        ("LightStrip_1F_-6.5_W", -9.0, well["x0"] - 0.4, -6.5),    # truncated 0.4m west of escalator well X=6.6
        ("LightStrip_1F_0.0_W", -9.8, at["x0"] - 0.4, 0.0),        # under Floor_2F_West only (not across open atrium/well)
        ("LightStrip_1F_6.5", -9.0, 9.0, 6.5),                     # under Floor_2F_North
        ("LightStrip_1F_10.8", -9.0, 9.0, 10.8),                   # under Floor_2F_North
    ]
    for name, x0, x1, y_l in light_strips_1f:
        add_box(name, x0, x1, y_l - 0.12, y_l + 0.12, c1 - 0.07, c1, m_light_strip, lights_col)
    for y_l in (-7.0, 10.8):
        add_box(f"LightStrip_2F_{y_l}", -9.5, 10.5, y_l - 0.12, y_l + 0.12, c2 - 0.07, c2, m_light_strip, lights_col)

    # -------------------------------------------------------------------------
    # 6. Area Lights (even bright commercial mall lighting)
    # -------------------------------------------------------------------------
    world = bpy.data.worlds.new("MallWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.74, 0.77, 0.82, 1.0)
    bg.inputs["Strength"].default_value = 0.24

    light_positions = [
        ("Light_Atrium_Top", (0, 0, 9.0), 520, 10, 7),
        ("Light_1F_SouthEntry", (0, -11.0, 4.1), 170, 5, 4),
        ("Light_1F_SW", (-6.8, -7.5, 4.1), 190, 5, 4),
        ("Light_1F_EastAtrium", (5.5, -1.5, 4.1), 210, 5, 5),
        ("Light_1F_EastCorridor", (14.5, 0.0, 4.1), 170, 6, 3),
        ("Light_1F_WestLobby", (-13.5, 0.0, 4.1), 150, 4, 4),
        ("Light_2F_EscalatorTop", (5.8, -11.2, 8.5), 180, 5, 4),
        ("Light_2F_SouthCorr", (-2.0, -7.0, 8.5), 190, 10, 3),
        ("Light_2F_WestCorr", (-8.2, 0.0, 8.5), 180, 3, 10),
        ("Light_2F_WestLobby", (-13.5, 0.0, 8.5), 150, 4, 4),
        ("Light_2F_Restroom", (-7.0, 10.8, 8.5), 140, 5, 3),
        ("Light_2F_BlindZone", (0.0, 11.0, 8.5), 100, 4, 3),
        ("Light_2F_KidsCorr", (7.5, 10.8, 8.5), 180, 6, 3),
    ]
    for lname, lpos, energy, sx, sy in light_positions:
        add_area_light(lname, lpos, energy, sx, sy, lights_col)

    # -------------------------------------------------------------------------
    # 7. Place 12 Security Cameras matching scenes.py
    # -------------------------------------------------------------------------
    for cam_spec in CAMERAS:
        cam_id = cam_spec["id"]
        cam_data = bpy.data.cameras.new(name=f"Cam_{cam_id}")
        cam_data.lens = cam_spec["lens_mm"]
        cam_data.sensor_width = SENSOR_WIDTH_MM
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.clip_start = 0.2
        cam_data.clip_end = 120.0

        cam_obj = bpy.data.objects.new(name=f"Cam_{cam_id}", object_data=cam_data)
        cam_obj.location = Vector(cam_spec["pos"])
        direction = Vector(cam_spec["look_at"]) - Vector(cam_spec["pos"])
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cams_col.objects.link(cam_obj)

        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=cam_spec["pos"])
        dome = bpy.context.active_object
        dome.name = f"Mount_{cam_id}"
        dome.data.materials.append(m_cam_body)
        dome.hide_render = True
        for col in list(dome.users_collection):
            col.objects.unlink(dome)
        cams_col.objects.link(dome)


def configure_render_engine() -> None:
    scene = bpy.context.scene
    engines = [item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 32

    scene.render.resolution_x = RENDER_WIDTH
    scene.render.resolution_y = RENDER_HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = (
        "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
    )


def verify_blender_camera_parity() -> None:
    """Cross-check Blender's world_to_camera_view against scenes.project_point()."""
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    max_err = 0.0
    for cam_spec in CAMERAS:
        cam_obj = bpy.data.objects[f"Cam_{cam_spec['id']}"]
        # Check look_at point and an offset test point
        for offset in ((0.0, 0.0, 0.0), (0.8, -0.5, 0.4), (-0.7, 0.6, -0.3)):
            pt = (
                cam_spec["look_at"][0] + offset[0],
                cam_spec["look_at"][1] + offset[1],
                cam_spec["look_at"][2] + offset[2],
            )
            co = world_to_camera_view(scene, cam_obj, Vector(pt))
            bu, bv = co.x, 1.0 - co.y
            p = project_point(pt, cam_spec["pos"], cam_spec["look_at"], cam_spec["lens_mm"])
            assert p is not None, f"Projection failed for {cam_spec['id']} at {pt}"
            err = max(abs(bu - p[0]), abs(bv - p[1]))
            max_err = max(max_err, err)
    print(f"Blender vs scenes.py camera projection parity max_err = {max_err:.6f} (PASS: < 1e-4)")
    assert max_err < 1e-4, f"Camera projection mismatch: {max_err}"


def verify_solid_mesh_collisions() -> None:
    """Verify 24fps 3D full-body capsules & 16-ray vertical cylinders (including ceiling/light strips/slabs)
    for target/guardian/decoy have ZERO solid-mesh collisions."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    floor_names = {
        "Floor_1F", "Floor_2F_North", "Floor_2F_West", "Floor_2F_South_Far", "Floor_2F_South_West",
        "Floor_2F_South_East", "Floor_2F_East_North", "Floor_2F_East_StripW", "Floor_2F_East_Side",
        "Escalator_1F_CombPlate", "Escalator_2F_CombPlate", "KidsZone_Mat", "MainDoor_Glass", "EastDoor_Glass",
    }
    bvh_lateral = []
    bvh_all = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        verts = [obj.matrix_world @ v.co for v in mesh.vertices]
        polys = [tuple(p.vertices) for p in mesh.polygons]
        tree = BVHTree.FromPolygons(verts, polys)
        eval_obj.to_mesh_clear()
        if obj.name not in ("MainDoor_Glass", "EastDoor_Glass"):
            bvh_all.append((obj.name, tree))
        if obj.name not in floor_names:
            bvh_lateral.append((obj.name, tree))

    ring_dirs = [(math.cos(math.pi * j / 8.0), math.sin(math.pi * j / 8.0)) for j in range(16)]

    for actor, height, radius in (("target", 1.22, 0.18), ("guardian", 1.64, 0.22), ("decoy", 1.22, 0.18)):
        path = TRAJECTORIES[actor]
        t_start, t_end = path[0][0], path[-1][0]
        n_frames = int(round((t_end - t_start) * 24))
        hits = {}
        cyl_hits = {}
        min_clear = 999.0
        min_info = None
        min_headroom = 999.0
        min_head_info = None
        sample_zs = (0.22, height * 0.55, height * 0.88, height)
        for f in range(n_frames + 1):
            t = t_start + f / 24.0
            pt = interp_trajectory(path, t)
            if pt is None:
                continue
            cx, cy, cz = pt
            # 1. Lateral + full-height BVH nearest-surface check (includes LightStrip_*, Ceiling_*, etc.)
            for hz in sample_zs:
                p = Vector((cx, cy, cz + hz))
                for name, bvh in bvh_lateral:
                    _, _, _, dist = bvh.find_nearest(p)
                    if dist is None:
                        continue
                    if dist < radius - 1e-4:
                        if name not in hits:
                            hits[name] = [round(t, 3), round(t, 3)]
                        else:
                            hits[name][1] = round(t, 3)
                    if not name.startswith(("Escalator_Up_Step", "Escalator_Up_Truss")):
                        clear = dist - radius
                        if clear < min_clear:
                            min_clear = clear
                            min_info = (round(t, 3), name, round(clear, 3))
            # 2. Exact 16-ray vertical full-body cylinder sweep [z+0.10, z+H] across ALL meshes (incl. floor slabs & lights)
            ray_len = height - 0.10
            up_vec = Vector((0.0, 0.0, 1.0))
            for dx, dy in ring_dirs:
                orig = Vector((cx + dx * radius, cy + dy * radius, cz + 0.10))
                for name, bvh in bvh_all:
                    loc, _, _, dist = bvh.ray_cast(orig, up_vec, ray_len)
                    if loc is not None:
                        if name not in cyl_hits:
                            cyl_hits[name] = [round(t, 3), round(t, 3)]
                        else:
                            cyl_hits[name][1] = round(t, 3)
            # 3. Overhead headroom above crown (z + H upward)
            crown = Vector((cx, cy, cz + height))
            for name, bvh in bvh_all:
                loc, _, _, dist = bvh.ray_cast(crown, up_vec, 10.0)
                if loc is not None and dist < min_headroom:
                    min_headroom = dist
                    min_head_info = (round(t, 3), name, round(dist, 3))
        print(
            f"BVH full-body check {actor:8s}: lateral_hits={hits} | cyl_hits={cyl_hits} "
            f"| min_net_clearance={min_info} | min_headroom={min_head_info}"
        )
        assert not hits, f"Lateral solid-mesh collision for {actor}: {hits}"
        assert not cyl_hits, f"Full-body cylinder collision for {actor}: {cyl_hits}"


def render_all_cameras(renders_dir: Path) -> None:
    renders_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    for cam_spec in CAMERAS:
        cam_id = cam_spec["id"]
        cam_obj = bpy.data.objects[f"Cam_{cam_id}"]
        scene.camera = cam_obj
        out_file = renders_dir / f"{cam_id}_render.png"
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {cam_id} ({cam_spec['name']}) -> {out_file}")


def main() -> None:
    clear_scene()
    build_mall()
    configure_render_engine()
    verify_blender_camera_parity()
    verify_solid_mesh_collisions()

    local_dir = SCRIPT_DIR / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    blend_path = local_dir / "mall_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender scene -> {blend_path}")

    render_all_cameras(local_dir / "renders")


if __name__ == "__main__":
    main()
