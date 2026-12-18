"""Blender Python script to build the 2-floor shopping mall 3D whitebox/architectural
model (`星悦广场`) with realistic proportions, place all 12 security cameras
matching `scenes.py`, save `local/mall_scene.blend`, and render empty-room views
for every camera to `local/renders/m01_render.png` .. `m12_render.png`.

Run headlessly:
    /Applications/Blender.app/Contents/MacOS/Blender --background --python \
        "数据集生成研究/商场走失/build_mall_blender.py"
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scenes import BUILDING, CAMERAS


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


def make_tiled_floor_material(name: str, color_a, color_b, scale: float = 16.0) -> bpy.types.Material:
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
        "Floor_1F_Tile", (0.72, 0.70, 0.66, 1.0), (0.60, 0.58, 0.54, 1.0), scale=28.0
    )
    m_floor2 = make_tiled_floor_material(
        "Floor_2F_Tile", (0.70, 0.69, 0.67, 1.0), (0.58, 0.57, 0.55, 1.0), scale=28.0
    )
    m_wall = make_material("Wall_White", (0.78, 0.77, 0.74, 1.0), roughness=0.80)
    m_ceiling = make_material("Ceiling_LightGray", (0.82, 0.82, 0.84, 1.0), roughness=0.85)
    m_pillar = make_material("Column_Stone", (0.58, 0.57, 0.55, 1.0), roughness=0.60)
    m_glass = make_material("Glass_Balustrade", (0.70, 0.86, 0.94, 1.0), roughness=0.1, alpha=0.35)
    m_metal = make_material("Brushed_Steel", (0.62, 0.65, 0.68, 1.0), roughness=0.30, metallic=0.85)
    m_dark_metal = make_material("Dark_Frame", (0.18, 0.20, 0.23, 1.0), roughness=0.35, metallic=0.65)
    m_step = make_material("Escalator_Step", (0.30, 0.32, 0.35, 1.0), roughness=0.5, metallic=0.4)
    m_wood = make_material("Warm_Wood", (0.66, 0.47, 0.30, 1.0), roughness=0.55)
    m_shop_warm = make_material("Shop_WarmBeige", (0.85, 0.76, 0.65, 1.0), roughness=0.6)
    m_shop_mint = make_material("Shop_Mint", (0.68, 0.82, 0.78, 1.0), roughness=0.6)
    m_shop_blue = make_material("Shop_Blue", (0.30, 0.50, 0.72, 1.0), roughness=0.5)
    m_kids_orange = make_material("Kids_Orange", (0.92, 0.48, 0.16, 1.0), roughness=0.45)
    m_kids_yellow = make_material("Kids_Yellow", (0.95, 0.78, 0.20, 1.0), roughness=0.45)
    m_kids_teal = make_material("Kids_Teal", (0.18, 0.68, 0.66, 1.0), roughness=0.45)
    m_restroom_sign = make_material("Sign_Blue", (0.14, 0.36, 0.66, 1.0), roughness=0.35, emission=0.4)
    m_light_strip = make_material("Light_Strip", (1.0, 0.98, 0.94, 1.0), roughness=0.2, emission=1.2)
    m_cam_body = make_material("Camera_Body", (0.12, 0.12, 0.14, 1.0), roughness=0.3, metallic=0.4)

    z1 = BUILDING["floor1_z"]
    z2 = BUILDING["floor2_z"]
    c2 = BUILDING["floor2_ceiling_z"]
    sky = BUILDING["skylight_z"]
    at = BUILDING["atrium"]

    # -------------------------------------------------------------------------
    # 1. Floor slabs & ceiling
    # -------------------------------------------------------------------------
    add_box("Floor_1F", -24, 24, -18, 18, -0.3, z1, m_floor1, arch_col)

    # 2F floor slab with atrium cutout (4 surrounding rectangles)
    slab_bot = z2 - BUILDING["slab_thickness"]
    add_box("Floor_2F_South", -24, 24, -18, at["y0"], slab_bot, z2, m_floor2, arch_col)
    add_box("Floor_2F_North", -24, 24, at["y1"], 18, slab_bot, z2, m_floor2, arch_col)
    add_box("Floor_2F_West", -24, at["x0"], at["y0"], at["y1"], slab_bot, z2, m_floor2, arch_col)
    add_box("Floor_2F_East", at["x1"], 24, at["y0"], at["y1"], slab_bot, z2, m_floor2, arch_col)

    # Cutout gap for escalator shaft on 2F? We place escalator rising into 2F south-east platform.
    # 2F ceiling around atrium + skylight frame above atrium
    add_box("Ceiling_2F_South", -24, 24, -18, at["y0"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_North", -24, 24, at["y1"], 18, c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_West", -24, at["x0"], at["y0"], at["y1"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Ceiling_2F_East", at["x1"], 24, at["y0"], at["y1"], c2, c2 + 0.3, m_ceiling, arch_col)
    add_box("Skylight_Roof", at["x0"] - 0.5, at["x1"] + 0.5, at["y0"] - 0.5, at["y1"] + 0.5, sky, sky + 0.2, m_glass, arch_col)
    for bx in (-6, -2, 2, 6):
        add_box(f"Skylight_Beam_{bx}", bx - 0.12, bx + 0.12, at["y0"], at["y1"], sky - 0.25, sky, m_dark_metal, arch_col)

    # Outer perimeter walls (1F + 2F)
    # South wall with main entrance opening X in [-3.2, 3.2] on 1F
    add_box("Wall_South_W", -24, -3.2, -18.3, -18.0, z1, c2, m_wall, arch_col)
    add_box("Wall_South_E", 3.2, 24, -18.3, -18.0, z1, c2, m_wall, arch_col)
    add_box("Wall_South_DoorHeader", -3.2, 3.2, -18.3, -18.0, 3.2, c2, m_wall, arch_col)
    # Main entrance glass doors & frame
    add_box("MainDoor_Glass", -3.2, 3.2, -18.08, -18.02, z1, 3.2, m_glass, arch_col)
    for dx in (-3.2, -1.6, 0.0, 1.6, 3.2):
        add_box(f"MainDoor_Mullion_{dx}", dx - 0.06, dx + 0.06, -18.12, -17.98, z1, 3.2, m_dark_metal, arch_col)

    add_box("Wall_North", -24, 24, 18.0, 18.3, z1, c2, m_wall, arch_col)
    add_box("Wall_West", -24.3, -24.0, -18, 18, z1, c2, m_wall, arch_col)
    # East wall with metro corridor door X=24, Y in [-2.2, 2.2] on 1F
    add_box("Wall_East_S", 24.0, 24.3, -18, -2.2, z1, c2, m_wall, arch_col)
    add_box("Wall_East_N", 24.0, 24.3, 2.2, 18, z1, c2, m_wall, arch_col)
    add_box("Wall_East_DoorHeader", 24.0, 24.3, -2.2, 2.2, 3.0, c2, m_wall, arch_col)
    add_box("EastDoor_Glass", 24.02, 24.08, -2.2, 2.2, z1, 3.0, m_glass, arch_col)
    for dy in (-2.2, -0.8, 0.8, 2.2):
        add_box(f"EastDoor_Mullion_{dy}", 23.98, 24.12, dy - 0.05, dy + 0.05, z1, 3.0, m_dark_metal, arch_col)

    # -------------------------------------------------------------------------
    # 2. Structural columns & 2F glass balustrade around atrium
    # -------------------------------------------------------------------------
    for cx in (-9.0, 9.0):
        for cy in (-6.0, 6.0):
            add_box(f"Atrium_Col_{cx}_{cy}", cx - 0.4, cx + 0.4, cy - 0.4, cy + 0.4, z1, c2, m_pillar, arch_col)
    # Additional corridor columns (including M08 occlusion column at (-1.0, -7.2) on 2F)
    add_box("Col_2F_South_Occlusion", -1.4, -0.6, -7.6, -6.8, z2, c2, m_pillar, arch_col)
    add_box("Col_1F_Entrance_W", -5.2, -4.5, -11.8, -11.1, z1, slab_bot, m_pillar, arch_col)
    add_box("Col_1F_Entrance_E", 4.5, 5.2, -11.8, -11.1, z1, slab_bot, m_pillar, arch_col)

    # 2F atrium glass balustrade (height 1.1m) + steel handrail
    for name, x0, x1, y0, y1 in (
        ("Balustrade_S", at["x0"], at["x1"], at["y0"] - 0.06, at["y0"] + 0.06),
        ("Balustrade_N", at["x0"], at["x1"], at["y1"] - 0.06, at["y1"] + 0.06),
        ("Balustrade_W", at["x0"] - 0.06, at["x0"] + 0.06, at["y0"], at["y1"]),
        ("Balustrade_E", at["x1"] - 0.06, at["x1"] + 0.06, at["y0"], at["y1"]),
    ):
        add_box(name, x0, x1, y0, y1, z2, z2 + 1.05, m_glass, arch_col)
        add_box(name + "_Rail", x0 - 0.04, x1 + 0.04, y0 - 0.04, y1 + 0.04, z2 + 1.05, z2 + 1.12, m_metal, arch_col)

    # -------------------------------------------------------------------------
    # 3. 1F Shops, Service Desk, East Corridor Walls, West Elevator Lobby
    # -------------------------------------------------------------------------
    # 1F Southwest Boutique Fashion Shop (X in [-24,-14], Y in [-18,-6])
    add_box("Shop1F_SW_WallE", -14.2, -14.0, -18, -12.5, z1, slab_bot, m_shop_warm, arch_col)
    add_box("Shop1F_SW_WindowE", -14.1, -14.02, -12.5, -6.5, z1, 3.0, m_glass, arch_col)
    add_box("Shop1F_SW_HeaderE", -14.2, -14.0, -12.5, -6.0, 3.0, slab_bot, m_dark_metal, arch_col)
    add_box("Shop1F_SW_WallN", -24, -14, -6.2, -6.0, z1, slab_bot, m_shop_warm, arch_col)
    # Promotional clothing rack outside SW boutique (where Mother G pauses at M02)
    add_box("Promo_Rack_Base", -12.4, -10.8, -8.2, -7.4, z1, 0.9, m_wood, props_col)
    add_box("Promo_Rack_Bar", -12.3, -10.9, -7.85, -7.75, 1.35, 1.42, m_metal, props_col)

    # 1F Southeast Cafe (X in [14,24], Y in [-18,-3])
    add_box("Shop1F_SE_WallW", 14.0, 14.2, -18, -3.0, z1, slab_bot, m_shop_mint, arch_col)
    add_box("Shop1F_SE_WallN", 14.0, 24.0, -3.2, -3.0, z1, slab_bot, m_wall, arch_col)
    # 1F Northeast Bookstore (X in [14,24], Y in [3,18])
    add_box("Shop1F_NE_WallW", 14.0, 14.2, 3.0, 18.0, z1, slab_bot, m_shop_warm, arch_col)
    add_box("Shop1F_NE_WallS", 14.0, 24.0, 3.0, 3.2, z1, slab_bot, m_wall, arch_col)
    # 1F Northwest Supermarket (X in [-24,-14], Y in [4,18])
    add_box("Shop1F_NW_WallE", -14.2, -14.0, 4.0, 18.0, z1, slab_bot, m_shop_blue, arch_col)
    add_box("Shop1F_NW_WallS", -24.0, -14.0, 4.0, 4.2, z1, slab_bot, m_wall, arch_col)

    # 1F Service Desk at (5.0..8.2, -5.2..-3.0)
    add_box("ServiceDesk_Counter", 5.0, 8.2, -5.2, -3.0, z1, 1.05, m_wood, props_col)
    add_box("ServiceDesk_Top", 4.9, 8.3, -5.3, -2.9, 1.05, 1.12, m_wall, props_col)

    # 1F & 2F West Elevator Lobby (X in [-22,-14], Y in [-4,4])
    for fl_name, fl_z, ceil_z in (("1F", z1, slab_bot), ("2F", z2, c2)):
        add_box(f"ElevLobby_{fl_name}_BackWall", -22.3, -22.0, -4.0, 4.0, fl_z, ceil_z, m_pillar, arch_col)
        add_box(f"ElevLobby_{fl_name}_WallS", -22.0, -14.0, -4.2, -4.0, fl_z, ceil_z, m_wall, arch_col)
        add_box(f"ElevLobby_{fl_name}_WallN", -22.0, -14.0, 4.0, 4.2, fl_z, ceil_z, m_wall, arch_col)
        for idx, elev in enumerate(BUILDING["elevators"], 1):
            ey = elev["y"]
            hw = elev["width"] / 2.0
            add_box(f"Elev_{fl_name}_{idx}_DoorL", -21.98, -21.90, ey - hw, ey - 0.02, fl_z, fl_z + elev["height"], m_metal, props_col)
            add_box(f"Elev_{fl_name}_{idx}_DoorR", -21.98, -21.90, ey + 0.02, ey + hw, fl_z, fl_z + elev["height"], m_metal, props_col)
            add_box(f"Elev_{fl_name}_{idx}_Frame", -22.02, -21.86, ey - hw - 0.12, ey + hw + 0.12, fl_z + elev["height"], fl_z + elev["height"] + 0.25, m_dark_metal, props_col)

    # -------------------------------------------------------------------------
    # 4. Escalators (1F -> 2F Up & Down)
    # -------------------------------------------------------------------------
    for esc_name, x_c in (("Escalator_Up", 10.5), ("Escalator_Down", 12.1)):
        steps = 25
        y_start, y_end = -1.5, -11.5
        for i in range(steps):
            t0 = i / steps
            t1 = (i + 1) / steps
            ys = y_start + (y_end - y_start) * t0
            ye = y_start + (y_end - y_start) * t1
            zs = z1 + (z2 - z1) * t0
            ze = z1 + (z2 - z1) * t1
            add_box(f"{esc_name}_Step_{i:02d}", x_c - 0.55, x_c + 0.55, min(ys, ye), max(ys, ye), zs - 0.15, ze, m_step, props_col)
        # Side glass balustrades & handrails along escalator slope
        for side in (-0.62, 0.62):
            p0 = Vector((x_c + side, y_start, z1 + 0.55))
            p1 = Vector((x_c + side, y_end, z2 + 0.55))
            mid = (p0 + p1) * 0.5
            vec = p1 - p0
            length = vec.length
            angle_x = math.atan2(vec.z, -vec.y)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid)
            rail = bpy.context.active_object
            rail.name = f"{esc_name}_Balustrade_{side:+.2f}"
            rail.scale = (0.08, length, 1.0)
            rail.rotation_euler = (-angle_x, 0.0, 0.0)
            rail.data.materials.append(m_glass)
            for col in list(rail.users_collection):
                col.objects.unlink(rail)
            props_col.objects.link(rail)

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid + Vector((0, 0, 0.55)))
            hand = bpy.context.active_object
            hand.name = f"{esc_name}_Handrail_{side:+.2f}"
            hand.scale = (0.12, length, 0.08)
            hand.rotation_euler = (-angle_x, 0.0, 0.0)
            hand.data.materials.append(m_dark_metal)
            for col in list(hand.users_collection):
                col.objects.unlink(hand)
            props_col.objects.link(hand)

    # -------------------------------------------------------------------------
    # 5. 2F Corridors, Shops, Restroom Corridor (M10) & Kids Zone Arch (M12)
    # -------------------------------------------------------------------------
    # 2F South shops wall (Y = -11.2, X in [-14, 7])
    add_box("Shop2F_South_Wall", -14.0, 7.0, -11.4, -11.2, z2, c2, m_shop_warm, arch_col)
    add_box("Shop2F_South_Win", -6.0, 3.0, -11.25, -11.15, z2 + 0.4, z2 + 2.8, m_glass, arch_col)

    # 2F West corridor outer walls (X = -14.2, south of lobby & north of lobby)
    add_box("Shop2F_West_S", -14.2, -14.0, -11.4, -4.0, z2, c2, m_wall, arch_col)
    add_box("Shop2F_West_N", -14.2, -14.0, 4.0, 16.0, z2, c2, m_wall, arch_col)

    # 2F Northwest Restroom corridor (X in [-14, -5], Y in [11, 16])
    add_box("Restroom2F_WallN", -14.0, 15.0, 16.0, 16.2, z2, c2, m_wall, arch_col)
    add_box("Restroom2F_WallS", -9.0, 15.0, 11.0, 11.2, z2, c2, m_wall, arch_col)
    # Partition separating M10 from blind rest area at X = -5.0 (with doorway Y in [12.5, 15.0])
    add_box("Restroom2F_PartS", -5.2, -5.0, 11.0, 12.5, z2, c2, m_wall, arch_col)
    add_box("Restroom2F_PartN", -5.2, -5.0, 15.0, 16.0, z2, c2, m_wall, arch_col)
    add_box("Restroom2F_Header", -5.2, -5.0, 12.5, 15.0, z2 + 2.7, c2, m_wall, arch_col)
    add_box("Restroom2F_Sign", -5.3, -5.2, 13.0, 14.5, z2 + 2.85, z2 + 3.25, m_restroom_sign, props_col)

    # Partition separating blind rest area from M12 north-east corridor at X = 2.0 (doorway Y in [12.5, 15.0])
    add_box("Kids2F_WestPartS", 2.0, 2.2, 11.0, 12.5, z2, c2, m_wall, arch_col)
    add_box("Kids2F_WestPartN", 2.0, 2.2, 15.0, 16.0, z2, c2, m_wall, arch_col)
    add_box("Kids2F_WestHeader", 2.0, 2.2, 12.5, 15.0, z2 + 2.7, c2, m_wall, arch_col)

    # 2F Kids Play Zone Colorful Archway at X = 15.0, Y in [11.5, 15.5]
    add_box("KidsZone_WallS", 15.0, 15.3, 11.0, 12.2, z2, c2, m_kids_yellow, props_col)
    add_box("KidsZone_WallN", 15.0, 15.3, 15.0, 16.2, z2, c2, m_kids_teal, props_col)
    add_box("KidsZone_ArchTop", 14.9, 15.4, 11.8, 15.4, z2 + 2.6, z2 + 3.5, m_kids_orange, props_col)
    add_box("KidsZone_InnerWall", 15.3, 24.0, 11.0, 16.2, z2, z2 + 0.05, m_kids_yellow, props_col)

    # Decorative ceiling light strips
    for y_l in (-14.5, -8.5, 0.0, 8.5, 13.5):
        add_box(f"LightStrip_1F_{y_l}", -12, 12, y_l - 0.15, y_l + 0.15, slab_bot - 0.08, slab_bot, m_light_strip, lights_col)
    for y_l in (-8.5, 13.5):
        add_box(f"LightStrip_2F_{y_l}", -12, 12, y_l - 0.15, y_l + 0.15, c2 - 0.08, c2, m_light_strip, lights_col)

    # -------------------------------------------------------------------------
    # 6. Area Lights (even bright commercial mall lighting)
    # -------------------------------------------------------------------------
    # World ambient
    world = bpy.data.worlds.new("MallWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.72, 0.75, 0.80, 1.0)
    bg.inputs["Strength"].default_value = 0.22

    light_positions = [
        # Atrium skylight fill
        ("Light_Atrium_Top", (0, 0, 9.4), 600, 14, 10),
        # 1F lights
        ("Light_1F_SouthEntry", (0, -14.5, 4.3), 180, 6, 4),
        ("Light_1F_SW", (-9.0, -8.0, 4.3), 200, 6, 5),
        ("Light_1F_EastAtrium", (8.5, -1.5, 4.3), 220, 6, 6),
        ("Light_1F_EastCorridor", (19.0, 0.0, 4.3), 180, 8, 3),
        ("Light_1F_WestLobby", (-18.0, 0.0, 4.3), 160, 5, 5),
        # 2F lights
        ("Light_2F_EscalatorTop", (10.5, -12.5, 8.9), 180, 5, 4),
        ("Light_2F_SouthCorr", (-1.0, -8.5, 8.9), 200, 12, 3),
        ("Light_2F_WestCorr", (-11.5, 1.5, 8.9), 190, 3, 12),
        ("Light_2F_WestLobby", (-18.0, 0.0, 8.9), 160, 5, 5),
        ("Light_2F_Restroom", (-9.5, 13.5, 8.9), 150, 6, 3),
        ("Light_2F_KidsCorr", (9.0, 13.5, 8.9), 190, 10, 3),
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
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.2
        cam_data.clip_end = 120.0

        cam_obj = bpy.data.objects.new(name=f"Cam_{cam_id}", object_data=cam_data)
        cam_obj.location = Vector(cam_spec["pos"])
        direction = Vector(cam_spec["look_at"]) - Vector(cam_spec["pos"])
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cams_col.objects.link(cam_obj)

        # Small dome marker at ceiling mount (hidden from camera renders so it never blocks its own lens)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=cam_spec["pos"])
        dome = bpy.context.active_object
        dome.name = f"Mount_{cam_id}"
        dome.data.materials.append(m_cam_body)
        dome.hide_render = True
        for col in list(dome.users_collection):
            col.objects.unlink(dome)
        cams_col.objects.link(dome)


def configure_render_engine() -> None:
    scene = bpy.context.scene
    # Use EEVEE Next (or EEVEE) if available for fast clean architectural renders, fallback to Cycles CPU.
    engines = [item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 32

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"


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

    local_dir = SCRIPT_DIR / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    blend_path = local_dir / "mall_scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender scene -> {blend_path}")

    render_all_cameras(local_dir / "renders")


if __name__ == "__main__":
    main()
