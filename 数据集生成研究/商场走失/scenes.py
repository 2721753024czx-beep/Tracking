"""Machine-readable schema, 3D geometry, camera topology, trajectories, projection proof,
timeline, and planned GT for the 2-floor shopping mall missing-child scenario (`商场走失`).

Single source of truth shared by:
- 场景设计.md (human-readable specification)
- build_mall_blender.py (Blender 3D scene modeling and 12 empty-room renders)
- draw_floorplan.py (2-floor top-down overview map with FOV cones, adjacency, routes)
- generate_docs.py -> 画面说明.md / 视频提示词.md / 审阅总览.md / local/frame_prompts.json
- gt-planned.json / cameras-planned.json / local/projection_proof.json
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

SCENE_ID = "mall_missing_child"
SCENE_NAME = "星悦广场两层商场儿童走失场景"
EPOCH_ISO = "2026-01-01T10:00:00+08:00"
EPOCH_TS = datetime.fromisoformat(EPOCH_ISO).timestamp()
CLIP_DURATION_S = 10.0
RENDER_WIDTH = 1280
RENDER_HEIGHT = 720
SENSOR_WIDTH_MM = 36.0
SENSOR_HEIGHT_MM = SENSOR_WIDTH_MM * RENDER_HEIGHT / RENDER_WIDTH  # 20.25 mm

# Dual-threshold protocol for Tracking 3.1 verification:
# - 0.65: Tracking 3.1 UI default similarity threshold (3.1/static/index.html)
# - 0.55: Cross-view benchmark threshold used in 5-scene baseline (数据集生成研究/README.md)
RECOMMENDED_THRESHOLDS = {
    "ui_default": 0.65,
    "benchmark_cross_view": 0.55,
    "note": "默认界面阈值 0.65 用于标准验收；0.55 用于跨视角与相似衣着干扰对照，两者均需在完整时间窗下分别记录结果。",
}

# Right-handed world coordinates in meters: +X East, +Y North, +Z Up.
# Origin (0, 0, 0) is the center of the 1F atrium floor.
BUILDING = {
    "width_x": 36.0,         # X in [-18, +18]
    "depth_y": 28.0,         # Y in [-14, +14]
    "floor1_z": 0.0,
    "floor1_ceiling_z": 4.4,
    "slab_thickness": 0.4,
    "floor2_z": 4.8,
    "floor2_ceiling_z": 8.8,
    "skylight_z": 9.6,
    "atrium": {"x0": -6.0, "x1": 6.0, "y0": -4.0, "y1": 4.0},
    "escalator_well_2f": {"x0": 6.6, "x1": 9.8, "y0": -10.0, "y1": -1.0},
    "escalator_up": {
        "x_center": 7.4,
        "width": 1.2,
        "y_start": -1.0,
        "y_end": -10.0,
        "z_start": 0.0,
        "z_end": 4.8,
        "slope_length_m": 10.20,
        "slope_deg": 28.1,
        "total_travel_s": 14,
        "blind_travel_s": 12,
        "note": "1F→2F 上行扶梯全程约 14 秒（00:23 踏上底端梳齿板 → 00:25 从 M04 出画 → 含 12 秒中段盲区 → 00:37 抵达 2F 顶端梳齿板），斜长 10.20 m，等效综合速率 0.73 m/s。",
    },
    "escalator_down": {
        "x_center": 9.0,
        "width": 1.2,
        "y_start": -10.0,
        "y_end": -1.0,
        "z_start": 4.8,
        "z_end": 0.0,
    },
    "service_desk": {
        "x0": 3.4,
        "x1": 5.8,
        "y0": -5.2,
        "y1": -3.6,
        "z0": 0.0,
        "z1": 1.05,
        "style": "单段长方形胡桃木格栅饰面配哑光白台面服务台（正面带小号「服务台」铭牌，台面仅置低矮显示器，无U形延伸与人员）",
    },
    "promo_rack": {
        "x0": -8.8,
        "x1": -7.8,
        "y0": -8.1,
        "y1": -7.3,
        "z0": 0.0,
        "z1": 1.38,
        "style": "西南精品服装店外摆原木叠放促销台与简约挂衣杆（仅叠放/悬挂衣物，严禁假人模特）",
    },
    "m08_occlusion_pillar": {
        "x0": -4.6,
        "x1": -3.5,
        "y0": -6.2,
        "y1": -5.1,
        "z0": 4.8,
        "z1": 8.8,
    },
    "blind_zone_2f": {
        "x0": -3.5,
        "x1": 3.5,
        "y0": 8.5,
        "y1": 14.0,
        "west_door_y": (11.0, 12.8),
        "east_door_y": (11.0, 12.8),
        "baffle_wall": {"x0": -0.1, "x1": 0.1, "y0": 10.0, "y1": 14.0, "z0": 4.8, "z1": 8.8},
        "note": "中置不透明错位隔墙（X=0, Y∈[10.0,14.0]）彻底阻断 M10 与 M12 之间直视通透，行人在盲区南侧通道（Y∈[8.5,10.0]）绕行并停留。",
    },
    "kids_zone_arch_2f": {
        "x": 11.5,
        "door_y": (9.5, 12.2),
        "zone_x": (11.5, 18.0),
        "zone_y": (4.0, 14.0),
    },
    "elevators": [
        {"name": "直梯1", "x": -16.5, "y": -1.4, "width": 1.3, "height": 2.25},
        {"name": "直梯2", "x": -16.5, "y": 1.4, "width": 1.3, "height": 2.25},
    ],
    "shops_style": {
        "1f_sw": "西南精品服装店（暖米石材框+玻璃橱窗，仅叠放衣桌与简约挂架，无假人模特与人形海报）",
        "1f_se": "东南咖啡烘焙店（薄荷绿与浅橡木立面，玻璃内见烘焙柜台与木质咖啡吧，无人形装饰）",
        "1f_ne": "东北文创书屋（浅橡木书架与阅读灯陈列，无人物立牌）",
        "1f_nw": "西北生活馆/超市入口（淡蓝灰门头与日用品陈列架，无人形装饰）",
        "2f_south": "2F 南侧亲子餐饮与母婴生活馆（浅橡木餐桌吊灯、折叠童车与母婴用品货架，严禁服装假人模特）",
        "2f_nw": "2F 西北母婴用品店（米白暖木货架与婴儿用品礼盒，无假人模特与玩偶）",
        "2f_ne_kids": "2F 东北「奇趣儿童区」彩色几何拱门（橙黄蓝绿门框，内部软包积木与海洋球池，走廊橱窗严禁毛绒玩偶或人形模型）",
    },
}

# Actors: 7-year-old target boy & lookalike boy keep reference images;
# Mother is fixed by text clothing description by default (optional ref noted separately).
ACTORS = {
    "target": {
        "code": "T",
        "role": "走失儿童（目标）",
        "description": (
            "虚构7岁男童，身高约1.22米，短黑发，穿亮黄色连帽防风外套、"
            "深蓝色牛仔长裤、白色运动鞋，背一个醒目的红色小双肩包。"
        ),
        "reference_file": "target_child_ref.png",
        "reference_required": True,
    },
    "decoy": {
        "code": "D",
        "role": "相似衣着干扰男童",
        "description": (
            "虚构7岁男童，身高体型与目标相近，短黑发，同样穿亮黄色连帽防风外套和深蓝色长裤，"
            "但背黑色斜挎小包（无红色双肩包）、穿黑色运动鞋。"
        ),
        "prompt_description": (
            "虚构7岁男童，身高约1.22米，短黑发，穿亮黄色连帽防风外套、深蓝色牛仔长裤、"
            "黑色运动鞋，斜挎一个黑色小包（背部无双肩包）。"
        ),
        "reference_file": "decoy_child_ref.png",
        "reference_required": True,
    },
    "guardian": {
        "code": "G",
        "role": "同行家属（母亲）",
        "description": (
            "虚构30余岁成年女性，身高约1.64米，长黑发扎马尾，穿米白色长袖针织开衫、"
            "浅卡其色直筒长裤、棕色平底鞋，肩背棕色托特包，左手提浅蓝色纸质购物袋。"
        ),
    },
}

# 3D trajectories: list of (common_time_s, x, y, z) in meters.
# All walking speeds stay within realistic 0.90–1.44 m/s (escalator 0.77 m/s, 14s total incl. 12s blind).
# Explicitly routes clear of escalator newels, 2F shop corners, and the blind-zone central baffle wall.
TRAJECTORIES = {
    "target": [
        (0.0,   3.05, -15.5, 0.0),  # Behind Wall_South_E outside south entrance -> M01 100% empty at 0.0s!
        (1.0,   1.90, -14.9, 0.0),  # 1.30 m/s outside south glass, heading to open center leaf X in [-1.4, 1.4]
        (2.0,   0.75, -14.2, 0.0),  # 1.35 m/s enters cleanly through open center sliding door (0.65m clear of mullions)
        (3.0,   0.05, -13.2, 0.0),  # 1.22 m/s
        (7.0,  -4.40, -10.2, 0.0),  # 1.35 m/s -> 00:07 exits M01 RIGHT 3% edge before M02 starts at 7.5s!
        (8.0,  -5.3,  -9.4, 0.0),   # 00:08 enters M02 (clip 1s) with mother G
        (10.0, -7.1,  -7.8, 0.0),   # 00:10 mother G stops at SW boutique promo rack
        (11.0, -6.9,  -7.4, 0.0),   # 00:11 child T separates from mother G
        (13.5, -3.8,  -5.6, 0.0),   # 00:13.5 (clip 6.5s) touches & completely clears M02 BEFORE clip 7.0s!
        (15.0, -2.1,  -4.5, 0.0),
        (16.0, -1.0,  -3.7, 0.0),   # 00:16 enters M03 LEFT (clip 1s)
        (19.0,  2.5,  -1.5, 0.0),   # passes cleanly NW of 1F Service Desk (no mid-clip split)
        (21.8,  5.9,   0.15, 0.0),  # approaches 0.50m north of Escalator_Up_Newel1F (Y=-0.35)
        (23.0,  7.4,   0.15, 0.04), # 00:23 enters up-escalator lane centered at X=7.4 (0.55m clear both newels)
        (23.8,  7.4,  -1.00, 0.06), # steps onto first escalator tread flush at Y=-1.0
        (25.0,  7.4,  -1.82, 0.50), # 00:25 exits M04 RIGHT 3% edge -> 12s blind on escalator
        (37.0,  7.4, -10.00, 4.86), # 00:37 reaches 2F escalator top comb plate (total 14s escalator)
        (38.0,  7.4, -11.15, 4.84), # walks straight south 0.50m clear of Escalator_Up_Newel2F (Y=-10.65)
        (39.6,  5.6, -11.15, 4.84), # turns West safely south of Newel2F
        (42.0,  3.1,  -9.20, 4.84), # 00:42 exits M07 RIGHT 3% edge (0.65m clear of Shop2F_South_Wall corner)
        (44.0,  1.0,  -7.50, 4.84), # 00:44 M08 walk along 2F south corridor
        (49.5, -5.2,  -7.50, 4.84), # ~00:50.75 M08 occluded near RIGHT edge behind structural pillar, NO 3% touch, NO reappear
        (51.5, -7.6,  -7.50, 4.84),
        (54.0, -8.2,  -5.00, 4.84), # 00:54 enters M09 LEFT (clip 2s), walks north past 2F west elevator lobby
        (59.0, -8.2,   1.30, 4.84), # 00:59 exits M09 RIGHT 3% edge
        (61.0, -8.2,   3.80, 4.84),
        (66.0, -8.2,  10.80, 4.84), # 01:06 enters M10 LEFT (clip 2s), walks east in 2F restroom corridor
        (71.0, -3.0,  11.60, 4.84), # 01:11 exits M10 RIGHT 3% edge into west blind doorway
        # 75-second blind zone (01:11 -> 02:26) with explicit detour around central baffle wall X=0, Y in [10.0, 14.0]
        (72.5, -1.6,  11.60, 4.84),
        (75.0, -1.6,   9.25, 4.84), # 0.75m clear of both Y=10.0 baffle and Y=8.5 south wall
        (78.5,  1.6,   9.25, 4.84), # clears baffle wall cleanly
        (80.0,  1.8,   9.35, 4.84),
        (141.5, 1.8,   9.35, 4.84), # rests in unmonitored drinking/nursery lounge
        (144.0, 1.8,  11.60, 4.84),
        (146.0, 3.8,  11.60, 4.84), # 02:26 emerges through east doorway into M12 LEFT (clip 2s)
        (151.0, 10.2, 11.20, 4.84), # 02:31 M12 exit RIGHT 3% edge into Kids Play Zone archway X=11.5
        (152.0, 11.6, 11.20, 4.84),
        (153.0, 13.0, 11.20, 4.84),
    ],
    "guardian": [
        (0.0,   3.45, -15.8, 0.0),  # Behind Wall_South_E outside south entrance beside T -> M01 100% empty at 0.0s!
        (1.0,   2.30, -15.2, 0.0),  # 1.30 m/s
        (2.0,   1.15, -14.45, 0.0), # 1.37 m/s enters cleanly through wide open center leaf X in [-1.4, 1.4]
        (3.0,   0.55, -13.4, 0.0),  # 1.21 m/s
        (7.0,  -4.15, -10.3, 0.0),  # 1.41 m/s
        (8.0,  -5.20,  -9.4, 0.0),  # 1.38 m/s
        (10.0, -7.35,  -7.6, 0.0),  # 1.40 m/s -> 00:10 stops 0.23m clear in front of SW boutique promo rack (X=-7.80)
        (17.0, -7.35,  -7.6, 0.0),  # stays ALONE in M02 frame from clip 7.0s to 10.0s (full 3+ seconds!)
    ],
    "decoy": [
        (22.25, 11.4, -1.2, 0.0),   # Inside 1F East Corridor along Y=-1.2: 100% OUTSIDE M03/M04 FOV!
        (28.75, 20.6, -1.2, 0.0),   # 1.415 m/s: M05 RIGHT-in (22.50s) -> LEFT 3% edge (27.75s) -> full exit <=28.50s
        (30.00, 22.0, -1.2, 0.0),   # 1.120 m/s: stays completely outside M05 left edge -> 1.50s empty tail (28.50..30.00s)
    ],
}

# 12 side-angled security cameras covering 1F (m01-m06) and 2F (m07-m12).
# Sensor width = 36mm equivalent: 20mm->84.0 deg, 22mm->78.6 deg, 23mm->76.1 deg, 24mm->73.7 deg, 28mm->65.5 deg.
CAMERAS = [
    {
        "id": "m01",
        "name": "1F-南主入口M01",
        "floor": "1F",
        "type": "3.6mm广角半球",
        "pos": (2.8, -8.5, 3.4),
        "look_at": (-0.8, -13.0, 0.9),
        "lens_mm": 24.0,
        "start_s": 0,
        "neighbors": ["m02"],
        "shared_with": None,
        "coverage": "侧斜俯拍南主入口玻璃大门内侧与门厅向西北进入西南通道的主动线；盲区在门外广场与南墙外侧。",
        "crowd": "低密度：1名穿灰色夹克的普通成年路人在门厅远端缓慢走过，不遮挡人物。",
        "events": [
            {
                "identity": "target",
                "companions": ["guardian"],
                "start_s": 0.25,
                "end_s": 7.25,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "男童 T 与母亲 G 并肩从南主入口进入：4fps 可见 0.25–7.25s（片内 0.25–7.25s），0.25s 左入画触边被 3.1 previous is False 过滤，以 1.22–1.35 m/s 自然步行至 6.75s（片内 6.75s）触及右 3% 边触发出口，4fps 末帧 7.25s（24fps 7.375s）。",
                "prompt_action": "片内 0 秒室内门厅为空场，左侧双层门斗的中央玻璃大门先行推开（或向两侧拉开）保持敞开通行状态；一名7岁男童与一位穿米白色长袖针织开衫、浅卡其色直筒长裤、棕色平底鞋、肩背棕色托特包且左手提浅蓝色纸质购物袋的30余岁母亲从门外走入（两人经已开启的门扇自然通行，切勿穿闭合玻璃门而过），约片内 2 秒并肩穿过中央敞开的玻璃门框步入室内大厅，随后自然向画面右侧步行，约片内 6.75 秒触及画面右侧边缘，约片内 7.3–7.5 秒一起从画面右侧完全走出画面，片内 8–10 秒保持空场。",
            }
        ],
        "capabilities": ["完整剧情起点", "家属同行入场", "直接触边出画"],
    },
    {
        "id": "m02",
        "name": "1F-中庭西侧M02",
        "floor": "1F",
        "type": "3.6mm广角半球",
        "pos": (-3.8, -12.2, 3.4),
        "look_at": (-7.4, -7.2, 0.8),
        "lens_mm": 26.0,
        "start_s": 7,
        "neighbors": ["m03", "m06"],
        "shared_with": None,
        "coverage": "侧斜俯拍西南精品服装店橱窗与外摆促销架、通往中庭东侧与西直梯厅的交叉通道；盲区为服装店内部货架后。",
        "crowd": "中低密度：通道远端1名深色外套普通成年路人缓慢走过，不遮挡母子。",
        "events": [
            {
                "identity": "target",
                "companions": ["guardian"],
                "start_s": 7.5,
                "end_s": 13.75,
                "entry": "下中偏左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "走失发生点与报警起查起点：4fps 有效框 7.50–13.75s（片内 0.50–6.75s），7.50s 下入画触边被 3.1 过滤；10.00s（片内 3.00s）母亲 G 停在促销台前挑衣，11.00s（片内 4.00s）男童 T 分离独自以 1.43 m/s 跑向东侧，13.50s（片内 6.50s）右缘触边触发出口，24fps 有效框末帧 13.833s（片内 6.833s），13.958s（片内 6.958s）余 1 点，14.000s（片内 7.000s）起彻底出画；片内 7.000–10.000s 母亲 G 严格单独留场满 3.000s（72/24 帧）。",
                "prompt_action": "片内约 0.5 秒一名7岁男童与一位穿米白色长袖针织开衫、浅卡其色直筒长裤、棕色平底鞋、肩背棕色托特包且左手提浅蓝色纸质购物袋的30余岁母亲从画面下侧偏左步入，两人保持左右横向错位半步同行（母亲偏左靠近服装店外摆促销台一侧，男童偏右走在通道内侧，全程互不前后重叠遮挡，男童亮黄色外套与红色小双肩包清晰外露）；片内 3 秒母亲停在左侧原木促销台前低头翻看叠放衣物并保持双脚原地驻足；片内 4 秒男童独自转身离开母亲，以自然小跑步态朝画面右侧跑去，片内 6.5 秒触及画面右侧边缘并于片内 7 秒前彻底走出画面右侧；片内 7 至 10 秒整整 3.00 秒内画面中仅剩母亲一人原地留在左侧促销台前看衣物，母亲全程不向右侧跟随、不离开画面。",
            }
        ],
        "capabilities": ["走失发生点(10s停/11s分离)", "报警推荐起查起点", "第7秒前彻底出画母亲单留满3秒", "并行触发(m03/m06)"],
    },
    {
        "id": "m03",
        "name": "1F-中庭东侧M03",
        "floor": "1F",
        "type": "3.6mm广角半球",
        "pos": (1.2, -7.4, 3.5),
        "look_at": (0.95, -1.2, 0.75),
        "lens_mm": 24.0,
        "start_s": 15,
        "neighbors": ["m04", "m05"],
        "shared_with": "m04",
        "coverage": "侧斜俯拍 1F 挑空中庭东半区、东侧胡桃木服务台与上行扶梯前平台西段；路径全程位于服务台西北侧无中段遮挡，原片与 M04 共视扶梯前平台。",
        "crowd": "中低密度：中庭北侧远端1–2名中性衣着成年路人缓慢经过，不遮挡男童。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 15.25,
                "end_s": 22.5,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "4fps 有效框单段连续 15.25–22.50s（片内 0.25–7.50s，无服务台中段割裂），15.25s 左入画触边与 15.50s 底边均被 3.1 previous is False 过滤，15.75s 进入画面内部后以 1.35–1.38 m/s 穿过中庭东侧并与 M04 原片共视（4fps 19.00–22.50s）；22.00s（片内 7.00s）触右 3% 边触发出口并排队检索 M04 与 M05，片内 7.50s（22.50s）4fps 仍有有效框（24fps 有效框末帧 22.667s，22.792s 余 1 点，22.833s 起彻底出画）。",
                "prompt_action": "片内 1 秒一名7岁男童独自从画面左侧快步走入中庭空地，沿地面由左向右穿过中庭东侧朝扶梯前平台方向前进，于片内 7 秒触及画面右侧边缘，片内 7.5 秒左右仍有身影掠过右边缘，约片内 7.8 秒后彻底走出画面右侧，片内 0 秒及 8–10 秒画面中无男童。",
            }
        ],
        "capabilities": ["单链路接力", "M03/M04原片共视", "触发M04/M05检索分支"],
    },
    {
        "id": "m04",
        "name": "1F-上行扶梯口M04",
        "floor": "1F",
        "type": "3.6mm平台半球",
        "pos": (2.6, -4.2, 3.5),
        "look_at": (5.2, 1.2, 0.75),
        "lens_mm": 24.0,
        "start_s": 18,
        "neighbors": ["m07"],
        "shared_with": "m03",
        "coverage": "从服务台侧斜向东北俯拍 1F 扶梯前共视平台与 1F→2F 上行扶梯底端入口及下段踏步；原片与 M03 共视平台，视角不包含东通道干扰男童 D（零串镜），盲区为扶梯中上段。",
        "crowd": "低密度：1名穿深灰外套的成年路人在下行扶梯外侧经过，不遮挡男童。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 19.0,
                "end_s": 25.5,
                "entry": "下中偏左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "原片 4fps 可见 19.00–25.50s（片内 1.00–7.50s，与 M03 原片共视 19.00–22.50s，干扰童 D 零串镜）；3.1 检索于 M03 出口触发 22.00s 起查本路即命中（检索段 22.00–25.50s）；23.00s 绕过扶梯左护柱正中踏上上行扶梯，24.75s（片内 6.75s）触右 3% 边触发出口，4fps 末帧 25.50s（24fps 25.625s）。物理扶梯全程 14.0s（含中段盲区 12.0s），4fps 采样至 M07 首帧 36.25s 间隔 10.75s（触边至 M07 首帧 11.50s）。",
                "prompt_action": "片内 1 秒一名7岁男童从画面下方偏左步入扶梯前空地，绕到上行自动扶梯正前方入口处，于片内 5 秒踏上向右上方缓缓运行的上行扶梯踏步，随扶梯上升移动至片内 7 秒半左右从画面右侧边缘完全离开画面，片内 0 秒与 8–10 秒画面中无男童。",
            }
        ],
        "capabilities": ["M03/M04原片共视", "无干扰童串镜", "与M05检索并行", "跨楼层扶梯起点(14秒含盲12秒)"],
    },
    {
        "id": "m05",
        "name": "1F-东通道口M05",
        "floor": "1F",
        "type": "2.8mm通道半球",
        "pos": (15.0, 2.3, 3.3),
        "look_at": (15.4, -1.4, 0.95),
        "lens_mm": 20.0,
        "start_s": 20,
        "neighbors": [],
        "shared_with": None,
        "coverage": "从北墙侧斜俯拍 1F 东通道（中庭东侧通往东尽头地铁商业连廊大门）；东大门外为无监控连廊，通道内路线与 M04 视野完全隔离。",
        "crowd": "低密度：通道远端1名穿深蓝外套的普通成年路人缓慢走过，不遮挡男童。",
        "events": [
            {
                "identity": "decoy",
                "companions": [],
                "start_s": 22.5,
                "end_s": 28.25,
                "entry": "右",
                "exit": "左",
                "exit_mode": "edge_3pct",
                "note": "相似衣着干扰男童 D（亮黄外套+深蓝裤，但背黑色斜挎小包、穿黑色运动鞋，无红色双肩包）：沿东通道南侧（Y=-1.2，M04 视野外）自西向东行进，监控视角为右入左出——4fps 有效框 22.50–28.25s（片内 2.50–8.25s），27.75s（片内 7.75s）触及左侧 3% 边触发出口，24fps 有效框末帧 28.292s，28.500s 仍余 1 个采样点，28.542s（片内 8.542s）起彻底出画全空，片尾全空 35/24 帧约 1.458s。与 M04 检索段严格重叠构成并行分支，人工核对背包与鞋色排除后收敛。",
                "prompt_action": "片内 2.5 秒一名7岁男童（穿亮黄色连帽防风外套、深蓝色长裤、黑色运动鞋，斜挎一个黑色小包，背部无双肩包）独自从画面右侧步入室内走廊，沿通道自然走向画面左侧的深灰框玻璃双开拉门；约片内 6.0–6.4 秒左侧玻璃拉门先行拉开（或由男童伸手拉开开启，切勿穿闭合玻璃门而过且不在门前停步），约片内 6.75 秒男童穿过敞开的玻璃门框步入门外连廊过渡区并继续向左直行，片内 7.75 秒触及画面最左侧边缘，片内 8.25–8.3 秒仍有身影掠过左边缘，约片内 8.55 秒起彻底走出画面左侧，片内 0–2 秒及 8.6–10 秒画面中无男童（片尾保留约 1.45 秒完全空场）。",
            }
        ],
        "capabilities": ["相似衣着干扰(黑斜挎包/黑鞋)", "与M04视野隔离零串镜", "与M04检索并行分支", "人工排除收敛"],
    },
    {
        "id": "m06",
        "name": "1F-西直梯厅M06",
        "floor": "1F",
        "type": "2.8mm广角半球",
        "pos": (-10.8, 2.8, 3.3),
        "look_at": (-16.2, -0.8, 1.1),
        "lens_mm": 20.0,
        "start_s": 13,
        "neighbors": ["m11"],
        "shared_with": None,
        "coverage": "俯拍 1F 西侧两部客梯厅与候梯区全貌；盲区为直梯轿厢内部。",
        "crowd": "低密度：仅1名穿深灰大衣的成年路人在电梯前静候，全程无儿童进入。",
        "events": [],
        "capabilities": ["负例分支(m02西邻无目标)", "直梯跨层邻接(1F→2F)"],
    },
    {
        "id": "m07",
        "name": "2F-扶梯到达口M07",
        "floor": "2F",
        "type": "4.0mm平台半球",
        "pos": (5.8, -5.9, 8.2),
        "look_at": (4.2, -11.0, 5.75),
        "lens_mm": 27.0,
        "start_s": 35,
        "neighbors": ["m08"],
        "shared_with": None,
        "coverage": "从 2F 扶梯孔西侧护栏旁斜向西南侧拍 2F 东南扶梯到达平台及转向 2F 南回廊通道；盲区为扶梯中段。",
        "crowd": "低密度：平台背景处1名穿米灰夹克的成年路人走过，不遮挡男童。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 36.25,
                "end_s": 43.0,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "跨楼层落点：物理扶梯全程 14.0s（含中段盲区 12.0s），4fps 于 36.25s（片内 1.25s，距 M04 末帧间隔 10.75s / 距 M04 触边 11.50s）从左侧扶梯口入画（36.25s 入画触边被 3.1 过滤），沿 2F 平台绕出护柱后转向南回廊，42.75s（片内 7.75s）触右 3% 边触发出口，4fps 末帧 43.00s（24fps 43.125s）。",
                "prompt_action": "片内约 1.25 秒一名7岁男童从画面左侧扶梯到达口走上二层平台，向前绕过扶梯顶端玻璃护栏立柱后转向画面右侧的二层南回廊方向自然步行（步速平稳，切勿在片内 7 秒提前走出画面），片内 7.75 秒触及画面右侧边缘，片内 8.0 秒左右在画面右边缘仍有清晰身影，约片内 8.25–8.3 秒后彻底走出画面右侧，片内 0–1 秒及 8.5–10 秒画面中无男童。",
            }
        ],
        "capabilities": ["跨楼层落点(扶梯14秒含盲12秒)", "直接触边出画"],
    },
    {
        "id": "m08",
        "name": "2F-南回廊M08",
        "floor": "2F",
        "type": "3.6mm回廊半球",
        "pos": (0.8, -4.3, 8.2),
        "look_at": (-1.5, -7.8, 5.45),
        "lens_mm": 24.0,
        "start_s": 42,
        "neighbors": ["m09"],
        "shared_with": None,
        "coverage": "侧斜俯拍 2F 南回廊中段（南侧为亲子餐饮/母婴馆玻璃橱窗，画面右侧近边缘处有一根完整落地结构石材立柱，柱后延伸出画）。",
        "crowd": "低密度：远端背景1名穿浅灰外套的成年路人走过，不遮挡男童行进中段。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 43.25,
                "end_s": 50.75,
                "entry": "左",
                "exit": "右侧近边柱后遮挡消失（不触3%边、不重现）",
                "exit_mode": "occluded_exit",
                "note": "边缘遮挡出画验证：4fps 可见 43.25–50.75s（片内 1.25–8.75s，43.25s 左入画触边被 3.1 过滤）；末帧 50.75s 框右缘 x2=0.926（距右缘 0.074 <= 0.12，未直接触 3% 边），随后被前景结构石材立柱完全遮挡并沿柱后出视野、至片尾 52.00s 不再重现，触发 3.1 occluded_exit 并打开 M09。",
                "prompt_action": "片内 1 秒一名7岁男童从画面左侧走入二层回廊，沿中段平稳向画面右侧行走，全程无折返；片内 8 秒半男童行至画面右侧那根大型石材立柱前并顺着走廊走入立柱背后被立柱完全遮挡消失，此后直至片内 10 秒结束男童不再从立柱后重新出现。",
            }
        ],
        "capabilities": ["末端近边柱遮挡出画(occluded_exit)", "不直接触3%边", "遮挡后不重现"],
    },
    {
        "id": "m09",
        "name": "2F-西回廊岔口M09",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (-6.2, -1.8, 8.2),
        "look_at": (-10.5, -1.6, 5.25),
        "lens_mm": 18.5,
        "start_s": 52,
        "neighbors": ["m10", "m11"],
        "shared_with": None,
        "coverage": "从 2F 中庭西护栏侧向西侧拍 2F 西回廊与西直梯厅入口岔口；左通南回廊，中后方为直梯厅入口，右通北侧卫生间通道。",
        "crowd": "低密度：1名普通路人在直梯厅口远端短暂走过，不遮挡男童。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 54.25,
                "end_s": 59.25,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "2F 分支点：4fps 可见 54.25–59.25s（片内 2.25–7.25s，54.25s 左入画触边被 3.1 过滤），沿西回廊直行经过西直梯厅岔口未拐入，58.75s（片内 6.75s）触右 3% 边触发出口并排队检索 M10 与 M11，4fps 末帧 59.25s（24fps 59.375s）。",
                "prompt_action": "画面正中后方为开放的二层西直梯厅及两扇不锈钢电梯门；片内约 2.25 秒一名7岁男童独自从画面左侧前景走廊步入，沿画面近景开阔地砖由左向右横向直行穿过岔口（电梯厅位于画面正后方，男童全程在前景横向直行、不向正后方电梯厅拐入），片内 6.75 秒触及画面右侧边缘，约片内 7.25–7.4 秒从画面右侧边缘完全走出画面，片内 0–2 秒与 7.6–10 秒画面中无男童。",
            }
        ],
        "capabilities": ["2F并行分支触发(m10/m11)", "直接触边出画"],
    },
    {
        "id": "m10",
        "name": "2F-卫生间通道M10",
        "floor": "2F",
        "type": "2.8mm通道半球",
        "pos": (-6.6, 8.6, 8.1),
        "look_at": (-6.2, 12.2, 5.65),
        "lens_mm": 20.0,
        "start_s": 64,
        "neighbors": ["m12"],
        "shared_with": None,
        "coverage": "从南墙侧斜俯拍 2F 西北卫生间/母婴室前通道；右侧尽头门洞通向带中置错位隔墙的无监控饮水与休息盲区，视角被隔墙阻断不可见 M12。",
        "crowd": "极低密度：空场为主，无其他行人遮挡。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 65.75,
                "end_s": 71.25,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "进入 2F 北侧盲区：4fps 可见 65.75–71.25s（片内 1.75–7.25s，入画首帧已在画面内部），71.00s（片内 7.00s）首次触右 3% 边并直接触发出口，4fps 末帧 71.25s（24fps 71.292s），随后沿 Y=9.25 绕过中置隔墙进入无监控休息区（剧情盲区 75.0s；4fps 末帧至 M12 首帧 146.50s 间隔 75.25s，触边至 M12 首帧 75.50s）。",
                "prompt_action": "片内约 1.75 秒一名7岁男童独自从画面左侧步入卫生间前走廊，沿走廊靠前侧平稳向画面最右侧直行，行至右侧「卫生间 / 母婴室」门洞处时先继续向右直行至片内 7.0 秒清晰触及画面最右侧边缘，随后再顺势向门洞内侧转入并于约片内 7.3 秒完全走出画面右侧（切勿在触及画面右边缘前提前向门洞深处拐弯隐没），片内 0–1.5 秒与 7.6–10 秒保持完全空场。",
            }
        ],
        "capabilities": ["盲区隔墙阻断透视", "75秒盲区消失起点", "直接触边出画"],
    },
    {
        "id": "m11",
        "name": "2F-西直梯厅M11",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (-10.8, 2.8, 8.1),
        "look_at": (-16.2, -0.8, 5.9),
        "lens_mm": 20.0,
        "start_s": 58,
        "neighbors": ["m06"],
        "shared_with": None,
        "coverage": "俯拍 2F 西侧两部客梯门与候梯厅全貌（与 1F M06 上下对齐）；盲区为轿厢内部。",
        "crowd": "低密度：仅1名穿米色风衣的成年女性在电梯前静候，全程无儿童进入。",
        "events": [],
        "capabilities": ["2F负例分支(m09西邻无目标)", "直梯跨层邻接(2F→1F)"],
    },
    {
        "id": "m12",
        "name": "2F-儿童区入口M12",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (7.3, 8.6, 8.1),
        "look_at": (7.9, 12.2, 5.75),
        "lens_mm": 19.0,
        "start_s": 144,
        "neighbors": [],
        "shared_with": None,
        "coverage": "从南墙侧斜俯拍 2F 北侧东段走廊与右侧「奇趣儿童区」彩色拱门入口；西侧隔墙阻断 M10 视野，东侧游乐区内部无监控（无出向邻居）。",
        "crowd": "低密度：1名穿浅蓝色衬衫的普通成年路人在走廊远端走过，不遮挡男童。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 146.5,
                "end_s": 152.25,
                "entry": "左",
                "exit": "右",
                "exit_mode": "edge_3pct",
                "note": "盲区重现与无邻居终点：剧情盲区 75.0s 后（4fps 采样间隔 M10 末帧 71.25s → M12 首帧 146.50s 为 75.25s），4fps 可见 146.50–152.25s（片内 2.50–8.25s，146.50s 左入画触边被 3.1 过滤），151.75s（片内 7.75s）触右 3% 边进入无监控儿童游乐区，4fps 末帧 152.25s（24fps 152.250s）；M12 出向邻接为空，最后出现锁定为 M12@152.25s（10:02:32.25）。",
                "prompt_action": "片内约 2.5 秒一名7岁男童独自从画面左侧走廊步入画面，沿走廊自然快步走向画面右侧完全敞开的彩色儿童游乐区入口（从左侧彩色门柱旁穿过无右侧门柱阻挡的敞开门洞），于片内 7.75 秒触及画面最右侧边缘，片内 8.25 秒左右从画面右侧边缘完全走出画面进入游乐区，片内 0–2 秒与 8.5–10 秒画面中无男童。",
            }
        ],
        "capabilities": ["75秒盲区后再出现", "触边无邻居终点", "最终出现位置"],
    },
]

CAMERA_BY_ID = {cam["id"]: cam for cam in CAMERAS}


def fmt_clock(offset_s: int | float) -> str:
    """Format offset seconds from 10:00:00 as MM:SS (integer) or MM:SS.xx (exact decimal, no rounding)."""
    val = round(float(offset_s), 3)
    mins = int(val // 60)
    rem = round(val - mins * 60, 3)
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    sec_str = f"{rem:05.2f}" if abs(rem * 100 - round(rem * 100)) < 1e-4 else f"{rem:06.3f}"
    return f"{mins:02d}:{sec_str}"


def camera_yaw_pitch_deg(cam: dict) -> tuple[float, float]:
    """Return (yaw_deg_from_east_ccw, pitch_deg_down) from pos -> look_at."""
    px, py, pz = cam["pos"]
    tx, ty, tz = cam["look_at"]
    dx, dy, dz = tx - px, ty - py, tz - pz
    horiz = math.hypot(dx, dy)
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(-dz, horiz))
    return round(yaw, 1), round(pitch, 1)


def hfov_deg(lens_mm: float, sensor_width_mm: float = SENSOR_WIDTH_MM) -> float:
    return round(math.degrees(2.0 * math.atan(sensor_width_mm / (2.0 * lens_mm))), 1)


# -----------------------------------------------------------------------------
# Exact 3D -> 2D Pinhole Projection + AABB Occlusion + Tracking 3.1 Proof
# -----------------------------------------------------------------------------

def get_architectural_occluders() -> list[tuple[float, float, float, float, float, float]]:
    """Return opaque architectural AABBs (x0,x1,y0,y1,z0,z1) matching build_mall_blender.py."""
    at = BUILDING["atrium"]
    well = BUILDING["escalator_well_2f"]
    z1 = BUILDING["floor1_z"]
    c1 = BUILDING["floor1_ceiling_z"]
    z2 = BUILDING["floor2_z"]
    c2 = BUILDING["floor2_ceiling_z"]
    sd = BUILDING["service_desk"]
    pr = BUILDING["promo_rack"]
    p8 = BUILDING["m08_occlusion_pillar"]
    bf = BUILDING["blind_zone_2f"]["baffle_wall"]
    bz = BUILDING["blind_zone_2f"]
    ka = BUILDING["kids_zone_arch_2f"]

    boxes = [
        # Atrium corner columns (0.7m x 0.7m, full height)
        (at["x0"] - 0.35, at["x0"] + 0.35, at["y0"] - 0.35, at["y0"] + 0.35, z1, c2),
        (at["x1"] - 0.35, at["x1"] + 0.35, at["y0"] - 0.35, at["y0"] + 0.35, z1, c2),
        (at["x0"] - 0.35, at["x0"] + 0.35, at["y1"] - 0.35, at["y1"] + 0.35, z1, c2),
        (at["x1"] - 0.35, at["x1"] + 0.35, at["y1"] - 0.35, at["y1"] + 0.35, z1, c2),
        # M08 2F South Corridor occlusion column
        (p8["x0"], p8["x1"], p8["y0"], p8["y1"], p8["z0"], p8["z1"]),
        # Outer south wall (door X in [-2.8, 2.8] open on 1F)
        (-18.0, -2.8, -14.3, -14.0, z1, c2),
        (2.8, 18.0, -14.3, -14.0, z1, c2),
        (-2.8, 2.8, -14.3, -14.0, 3.0, c2),
        # Outer east wall (metro door Y in [-2.0, 2.0] open on 1F)
        (18.0, 18.3, -14.0, -2.0, z1, c2),
        (18.0, 18.3, 2.0, 14.0, z1, c2),
        # 2F floor slab rectangles (atrium + escalator cutout open!)
        (-18.0, 18.0, at["y1"], 14.0, c1, z2),
        (-18.0, at["x0"], at["y0"], at["y1"], c1, z2),
        (-18.0, 18.0, -14.0, well["y0"], c1, z2),
        (-18.0, well["x0"], well["y0"], at["y0"], c1, z2),
        (well["x1"], 18.0, well["y0"], at["y0"], c1, z2),
        (at["x1"], 18.0, well["y1"], at["y1"], c1, z2),
        (at["x1"], well["x0"], at["y0"], well["y1"], c1, z2),
        (well["x1"], 18.0, at["y0"], well["y1"], c1, z2),
        # 1F Service Desk & SW Boutique Wall + Promo Rack
        (sd["x0"], sd["x1"], sd["y0"], sd["y1"], sd["z0"], sd["z1"]),
        (-9.7, -9.5, -14.0, -4.5, z1, c1),
        (pr["x0"], pr["x1"], pr["y0"], pr["y1"], pr["z0"], 0.9),
        # 1F SE Cafe & NE Bookstore
        (10.5, 10.7, -14.0, -2.5, z1, c1),
        (10.5, 18.0, -2.7, -2.5, z1, c1),
        (10.5, 10.7, 2.5, 14.0, z1, c1),
        (10.5, 18.0, 2.5, 2.7, z1, c1),
        # 2F South Shops wall (ends at X=3.0 leaving SE arrival landing open)
        (-10.5, 3.0, -10.0, -9.8, z2, c2),
        # 2F North Corridor Walls, Blind-Zone Partitions & Staggered Baffle Wall
        (-10.5, ka["x"], 13.0, 13.2, z2, c2),
        (-6.0, ka["x"], 8.3, 8.5, z2, c2),
        (bz["x0"] - 0.1, bz["x0"] + 0.1, 8.5, bz["west_door_y"][0], z2, c2),
        (bz["x0"] - 0.1, bz["x0"] + 0.1, bz["west_door_y"][1], 13.2, z2, c2),
        (bf["x0"], bf["x1"], bf["y0"], bf["y1"], bf["z0"], bf["z1"]),
        (bz["x1"] - 0.1, bz["x1"] + 0.1, 8.5, bz["east_door_y"][0], z2, c2),
        (bz["x1"] - 0.1, bz["x1"] + 0.1, bz["east_door_y"][1], 13.2, z2, c2),
        # 2F Kids Zone Archway side walls
        (ka["x"], ka["x"] + 0.3, 8.5, ka["door_y"][0], z2, c2),
        (ka["x"], ka["x"] + 0.3, ka["door_y"][1], 13.2, z2, c2),
    ]
    return boxes


def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a):
    length = math.sqrt(_vec_dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length)


def cam_basis(pos: tuple[float, float, float], look_at: tuple[float, float, float]):
    fwd = _vec_norm(_vec_sub(look_at, pos))
    right = _vec_norm(_vec_cross(fwd, (0.0, 0.0, 1.0)))
    up = _vec_cross(right, fwd)
    return right, up, fwd


def project_point(
    pt: tuple[float, float, float],
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    lens_mm: float,
) -> tuple[float, float, float] | None:
    right, up, fwd = cam_basis(pos, look_at)
    d = _vec_sub(pt, pos)
    z = _vec_dot(d, fwd)
    if z <= 0.15:
        return None
    x = _vec_dot(d, right)
    y = _vec_dot(d, up)
    u = 0.5 + (x / z) * (lens_mm / SENSOR_WIDTH_MM)
    v = 0.5 - (y / z) * (lens_mm / SENSOR_HEIGHT_MM)
    return (u, v, z)


def _ray_hits_aabb(orig, target, box) -> bool:
    d = _vec_sub(target, orig)
    tmin, tmax = 0.005, 0.995
    for i in range(3):
        b0, b1 = box[2 * i], box[2 * i + 1]
        if abs(d[i]) < 1e-9:
            if orig[i] < b0 or orig[i] > b1:
                return False
        else:
            t1 = (b0 - orig[i]) / d[i]
            t2 = (b1 - orig[i]) / d[i]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def project_person_bbox(
    center_xyz: tuple[float, float, float],
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    lens_mm: float,
    occluders: list[tuple[float, float, float, float, float, float]],
    height: float = 1.22,
    radius: float = 0.18,
) -> tuple[float, float, float, float] | None:
    cx, cy, cz = center_xyz
    right, _, _ = cam_basis(pos, look_at)
    vis_u, vis_v = [], []
    for si in range(-4, 5):
        off = (si / 4.0) * radius
        for sj in range(6):
            hz = (sj / 5.0) * height
            pt = (cx + right[0] * off, cy + right[1] * off, cz + hz)
            p = project_point(pt, pos, look_at, lens_mm)
            if p is None:
                continue
            if not (0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0):
                continue
            if occluders and any(_ray_hits_aabb(pos, pt, b) for b in occluders):
                continue
            vis_u.append(p[0])
            vis_v.append(p[1])
    if len(vis_u) < 8:
        return None
    u0, u1 = min(vis_u), max(vis_u)
    v0, v1 = min(vis_v), max(vis_v)
    if (u1 - u0) * RENDER_WIDTH < 16 or (v1 - v0) * RENDER_HEIGHT < 45:
        return None
    return (u0, v0, u1, v1)


def interp_trajectory(waypoints: list[tuple[float, float, float, float]], t: float):
    if t < waypoints[0][0] or t > waypoints[-1][0]:
        return None
    for i in range(len(waypoints) - 1):
        t0, x0, y0, z0 = waypoints[i]
        t1, x1, y1, z1 = waypoints[i + 1]
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), z0 + f * (z1 - z0))
    return None


def _edge_3pct(u0: float, v0: float, u1: float, v1: float) -> bool:
    """Exact Tracking 3.1 search.edge() rule (3% border)."""
    return u0 <= 0.03 or u1 >= 0.97 or v0 <= 0.03 or v1 >= 0.97


def _occluded_exit_31(
    boxes: list[list[float]],
    near_margin: float = 0.12,
    approach_margin: float = 0.30,
    min_speed: float = 0.06,
    horizon: float = 2.5,
) -> bool:
    """Exact copy of Tracking 3.1 search.occluded_exit() for standalone verification."""
    if len(boxes) < 2:
        return False
    t1, x1, y1, x2, y2 = boxes[-1][:5]
    ref = next((box for box in reversed(boxes[:-1]) if t1 - box[0] >= 0.75), boxes[0])
    dt = t1 - ref[0]
    if dt <= 0:
        return False
    vx = ((x1 + x2) - (ref[1] + ref[3])) / (2 * dt)
    vy = ((y1 + y2) - (ref[2] + ref[4])) / (2 * dt)
    first = boxes[0]
    dx_all = ((x1 + x2) - (first[1] + first[3])) / 2
    dy_all = ((y1 + y2) - (first[2] + first[4])) / 2
    edges = (
        (max(0.0, x1), -vx, -dx_all),
        (max(0.0, 1.0 - x2), vx, dx_all),
        (max(0.0, y1), -vy, -dy_all),
        (max(0.0, 1.0 - y2), vy, dy_all),
    )
    for dist, speed, disp_all in edges:
        if dist <= near_margin and speed >= -0.02 and (speed > 0 or disp_all > 0.02):
            return True
        if dist <= approach_margin and speed >= min_speed and dist / speed <= horizon:
            return True
    return False


def compute_projection_proof() -> dict:
    """Compute exact 4fps 3D->2D projection proof for all 12 cameras, trajectories,
    M03/M04 raw co-visibility, M02 mother stay-in-frame, blind-zone baffle line-of-sight block,
    M08 near-edge column occlusion, and walking speeds."""
    occluders = get_architectural_occluders()

    # 1. Segment walking speed audit
    speed_segments = []
    wp = TRAJECTORIES["target"]
    for i in range(len(wp) - 1):
        t0, x0, y0, z0 = wp[i]
        t1, x1, y1, z1 = wp[i + 1]
        dt = t1 - t0
        dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        speed_segments.append(
            {
                "t0_s": t0,
                "t1_s": t1,
                "dt_s": round(dt, 2),
                "dist_m": round(dist, 2),
                "speed_mps": round(dist / dt, 2) if dt > 0 else 0.0,
            }
        )

    # 2. Per-camera 4fps projection & trigger proof
    per_camera = {}
    for cam in CAMERAS:
        cid = cam["id"]
        s0 = float(cam["start_s"])
        s1 = s0 + CLIP_DURATION_S
        if not cam["events"]:
            per_camera[cid] = {
                "camera": cid,
                "role": "negative",
                "clip_window_s": [s0, s1],
                "empty_at_0s": True,
                "visible_frames_4fps": 0,
                "trigger_mode": "none",
            }
            continue

        actor_key = cam["events"][0]["identity"]
        path = TRAJECTORIES[actor_key]
        boxes = []
        prev_near = None
        first_any_edge = None
        direct_edge = None
        for step in range(41):
            t = s0 + step * 0.25
            pt = interp_trajectory(path, t)
            if pt is None:
                continue
            proj = project_person_bbox(pt, cam["pos"], cam["look_at"], cam["lens_mm"], occluders)
            if proj is None:
                continue
            u0, v0, u1, v1 = proj
            boxes.append([t, u0, v0, u1, v1])
            near = _edge_3pct(u0, v0, u1, v1)
            if near:
                sides = "+".join(
                    s
                    for s, cond in (("L", u0 <= 0.03), ("R", u1 >= 0.97), ("T", v0 <= 0.03), ("B", v1 >= 0.97))
                    if cond
                )
                if first_any_edge is None:
                    first_any_edge = {
                        "common_s": round(t, 2),
                        "clip_s": round(t - s0, 2),
                        "sides": sides,
                        "bbox_norm": [round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3)],
                        "filtered_as_entry": bool(prev_near is not False),
                    }
                if prev_near is False and direct_edge is None:
                    direct_edge = {
                        "common_s": round(t, 2),
                        "clip_s": round(t - s0, 2),
                        "sides": sides,
                        "bbox_norm": [round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3)],
                    }
            prev_near = near

        occ_triggered = False
        occ_margin = None
        if direct_edge is None and boxes and (s1 - boxes[-1][0] >= 0.5):
            occ_triggered = _occluded_exit_31(boxes)
            occ_margin = round(min(boxes[-1][1], 1.0 - boxes[-1][3], boxes[-1][2], 1.0 - boxes[-1][4]), 3)

        max_h_px = round(max((b[4] - b[2]) * RENDER_HEIGHT for b in boxes), 1) if boxes else 0.0
        per_camera[cid] = {
            "camera": cid,
            "role": "decoy" if actor_key == "decoy" else "target",
            "entry": cam["events"][0]["entry"],
            "exit": cam["events"][0]["exit"],
            "clip_window_s": [s0, s1],
            "empty_at_0s": bool(not boxes or boxes[0][0] > s0),
            "empty_at_end_s": bool(not boxes or boxes[-1][0] < s1),
            "visible_frames_4fps": len(boxes),
            "visible_common_s": [round(boxes[0][0], 2), round(boxes[-1][0], 2)] if boxes else None,
            "visible_clip_s": [round(boxes[0][0] - s0, 2), round(boxes[-1][0] - s0, 2)] if boxes else None,
            "first_bbox_norm": [round(v, 3) for v in boxes[0][1:5]] if boxes else None,
            "last_bbox_norm": [round(v, 3) for v in boxes[-1][1:5]] if boxes else None,
            "max_height_px": max_h_px,
            "first_edge_contact_3pct": first_any_edge,
            "direct_3pct_edge": direct_edge,
            "occluded_exit_31": occ_triggered,
            "occluded_last_edge_dist": occ_margin,
            "reappear_after_last": False,
            "trigger_mode": (
                "edge_3pct"
                if direct_edge is not None
                else ("occluded_exit" if occ_triggered else "none")
            ),
            "trigger_common_s": (
                direct_edge["common_s"]
                if direct_edge is not None
                else (round(boxes[-1][0], 2) if occ_triggered else None)
            ),
        }

    # 3. 24fps 3-tier exit proof (edge trigger / valid bbox end / completely absent full-empty start)
    def _audit_24fps_actor(cid: str, actor_key: str, height: float = 1.22, radius: float = 0.18) -> dict:
        c = CAMERA_BY_ID[cid]
        s0 = float(c["start_s"])
        right, _, _ = cam_basis(c["pos"], c["look_at"])
        bbox_frames = []
        any_frames = []
        for f in range(240):
            t = s0 + f / 24.0
            pt = interp_trajectory(TRAJECTORIES[actor_key], t)
            if pt is None:
                continue
            if project_person_bbox(pt, c["pos"], c["look_at"], c["lens_mm"], occluders, height=height, radius=radius):
                bbox_frames.append(f)
            cx, cy, cz = pt
            any_vis = False
            for si in range(-4, 5):
                off = (si / 4.0) * radius
                for sj in range(6):
                    hz = (sj / 5.0) * height
                    q = (cx + right[0] * off, cy + right[1] * off, cz + hz)
                    p = project_point(q, c["pos"], c["look_at"], c["lens_mm"])
                    if p and 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0:
                        if not any(_ray_hits_aabb(c["pos"], q, b) for b in occluders):
                            any_vis = True
                            break
                if any_vis:
                    break
            if any_vis:
                any_frames.append(f)
        last_any_f = any_frames[-1] if any_frames else -1
        first_empty_f = last_any_f + 1
        tail_empty_frames = max(0, 240 - first_empty_f)
        return {
            "bbox_common_s": [round(s0 + bbox_frames[0] / 24.0, 3), round(s0 + bbox_frames[-1] / 24.0, 3)] if bbox_frames else None,
            "bbox_clip_s": [round(bbox_frames[0] / 24.0, 3), round(bbox_frames[-1] / 24.0, 3)] if bbox_frames else None,
            "any_sample_common_s": [round(s0 + any_frames[0] / 24.0, 3), round(s0 + last_any_f / 24.0, 3)] if any_frames else None,
            "any_sample_clip_s": [round(any_frames[0] / 24.0, 3), round(last_any_f / 24.0, 3)] if any_frames else None,
            "first_full_empty_common_s": round(s0 + first_empty_f / 24.0, 3) if first_empty_f <= 240 else None,
            "first_full_empty_clip_s": round(first_empty_f / 24.0, 3) if first_empty_f <= 240 else None,
            "tail_full_empty_frames_24fps": tail_empty_frames,
            "tail_full_empty_duration_s": round(tail_empty_frames / 24.0, 3),
        }

    m02 = CAMERA_BY_ID["m02"]
    m02_24 = _audit_24fps_actor("m02", "target")
    g_stay = []
    for t in (10.0, 11.0, 14.0, 15.0, 16.0, 17.0):
        pt = interp_trajectory(TRAJECTORIES["guardian"], t)
        box = project_person_bbox(pt, m02["pos"], m02["look_at"], m02["lens_mm"], occluders, height=1.64, radius=0.22)
        g_stay.append({"common_s": t, "clip_s": t - m02["start_s"], "visible": box is not None, "bbox_norm": [round(v, 3) for v in box] if box else None})

    m03_24 = _audit_24fps_actor("m03", "target")
    m05_24 = _audit_24fps_actor("m05", "decoy")

    # 4. M03/M04 raw co-visibility, M04 decoy isolation, & 3.1 retrieval grouping proof
    m03, m04 = CAMERA_BY_ID["m03"], CAMERA_BY_ID["m04"]
    covis_ts = []
    for step in range(41):
        t = 18.0 + step * 0.25
        pt = interp_trajectory(TRAJECTORIES["target"], t)
        if pt is None:
            continue
        p3 = project_person_bbox(pt, m03["pos"], m03["look_at"], m03["lens_mm"], occluders)
        p4 = project_person_bbox(pt, m04["pos"], m04["look_at"], m04["lens_mm"], occluders)
        if p3 and p4:
            covis_ts.append(t)

    decoy_leak = {}
    for cid in ("m03", "m04"):
        c = CAMERA_BY_ID[cid]
        hits = []
        for step in range(41):
            t = float(c["start_s"]) + step * 0.25
            pt = interp_trajectory(TRAJECTORIES["decoy"], t)
            if pt and project_person_bbox(pt, c["pos"], c["look_at"], c["lens_mm"], occluders):
                hits.append(round(t, 2))
        decoy_leak[cid] = hits

    m03_trig = per_camera["m03"]["trigger_common_s"]
    m03_vis = per_camera["m03"]["visible_common_s"]
    m04_ret_boxes = []
    m04_ret_prev = None
    m04_ret_edge = None
    for step in range(41):
        t = float(m04["start_s"]) + step * 0.25
        if t < m03_trig - 1e-6:
            continue
        pt = interp_trajectory(TRAJECTORIES["target"], t)
        if pt is None:
            continue
        proj = project_person_bbox(pt, m04["pos"], m04["look_at"], m04["lens_mm"], occluders)
        if proj is None:
            continue
        m04_ret_boxes.append([t, *proj])
        near = _edge_3pct(*proj)
        if near and m04_ret_prev is False and m04_ret_edge is None:
            m04_ret_edge = round(t, 2)
        m04_ret_prev = near

    m05_vis = per_camera["m05"]["visible_common_s"]
    m04_ret_window = [round(m04_ret_boxes[0][0], 2), round(m04_ret_boxes[-1][0], 2)] if m04_ret_boxes else None
    m04_m05_overlap_s = (
        round(max(0.0, min(m04_ret_window[1], m05_vis[1]) - max(m04_ret_window[0], m05_vis[0])), 2)
        if (m04_ret_window and m05_vis)
        else 0.0
    )
    m03_m04_tail_overlap_s = (
        round(max(0.0, m03_vis[1] - m04_ret_window[0]), 2)
        if (m03_vis and m04_ret_window)
        else 0.0
    )

    # 5. M10 <-> M12 blind-zone baffle line-of-sight block proof
    baffle = BUILDING["blind_zone_2f"]["baffle_wall"]
    baffle_box = (baffle["x0"], baffle["x1"], baffle["y0"], baffle["y1"], baffle["z0"], baffle["z1"])
    m10_pos = CAMERA_BY_ID["m10"]["pos"]
    m12_pos = CAMERA_BY_ID["m12"]["pos"]
    m10_to_m12_blocked = all(
        _ray_hits_aabb(m10_pos, (3.5, y, z), baffle_box)
        for y in (11.2, 11.9, 12.6)
        for z in (5.5, 6.5, 7.4)
    )
    m12_to_m10_blocked = all(
        _ray_hits_aabb(m12_pos, (-3.5, y, z), baffle_box)
        for y in (11.2, 11.9, 12.6)
        for z in (5.5, 6.5, 7.4)
    )

    # 6. M08 column projection span check
    p8 = BUILDING["m08_occlusion_pillar"]
    m08 = CAMERA_BY_ID["m08"]
    col_us = []
    for x in (p8["x0"], p8["x1"]):
        for y in (p8["y0"], p8["y1"]):
            for z in (4.8, 6.2):
                p = project_point((x, y, z), m08["pos"], m08["look_at"], m08["lens_mm"])
                if p:
                    col_us.append(p[0])

    # 7. Story vs 4fps sampled gap reconciliation (escalator 12s & 2F blind zone 75s)
    m04_p, m07_p = per_camera["m04"], per_camera["m07"]
    m10_p, m12_p = per_camera["m10"], per_camera["m12"]
    story_vs_sampled_gaps = {
        "escalator_1f_to_2f": {
            "story_total_ride_s": 14.0,
            "story_blind_gap_s": 12.0,
            "m04_exit_trigger_s": m04_p["trigger_common_s"],
            "m04_4fps_last_visible_s": m04_p["visible_common_s"][1],
            "m07_4fps_first_visible_s": m07_p["visible_common_s"][0],
            "sampled_interclip_gap_s": round(m07_p["visible_common_s"][0] - m04_p["visible_common_s"][1], 2),
            "sampled_trigger_to_next_start_s": round(m07_p["visible_common_s"][0] - m04_p["trigger_common_s"], 2),
            "note": "剧情/物理上行扶梯全程 14.0s（23.0–37.0s，含中段盲区 12.0s：25.0–37.0s）；4fps 采样实测 M04 末帧 25.50s 至 M07 首帧 36.25s 间隔 10.75s（M04 触边 24.75s 至 M07 首帧间隔 11.50s），因 M04 可见下段踏步尾帧且 M07 可见上段梳齿板前露出。",
        },
        "blind_zone_2f_m10_to_m12": {
            "story_blind_gap_s": 75.0,
            "m10_exit_trigger_s": m10_p["trigger_common_s"],
            "m10_4fps_last_visible_s": m10_p["visible_common_s"][1],
            "m12_4fps_first_visible_s": m12_p["visible_common_s"][0],
            "sampled_interclip_gap_s": round(m12_p["visible_common_s"][0] - m10_p["visible_common_s"][1], 2),
            "sampled_trigger_to_next_start_s": round(m12_p["visible_common_s"][0] - m10_p["trigger_common_s"], 2),
            "note": "剧情盲区时长约 75.0s（01:11 离开 M10 通道 → 02:26 离开东侧门洞）；4fps 采样实测 M10 末帧 71.25s 至 M12 首帧 146.50s 间隔 75.25s（M10 触边 71.00s 至 M12 首帧间隔 75.50s）。",
        },
    }

    return {
        "render_resolution": [RENDER_WIDTH, RENDER_HEIGHT],
        "sensor_mm": [SENSOR_WIDTH_MM, SENSOR_HEIGHT_MM],
        "speed_segments": speed_segments,
        "cameras": per_camera,
        "edge_trigger_rule_31": {
            "source": "3.1/vision.py:81-84 & 3.1/search.py:36-38,68-79",
            "edge_margin_ratio": 0.03,
            "direct_trigger_condition": "near and (previous is False) and (clip['edge'] is None) — 入画首帧(previous is None)或连续贴入画边(previous is True)均被过滤，仅在完整进入画面内部(previous=False)后再触及 3% 边界时触发出口。",
            "occluded_trigger_condition": "clip['edge'] is None 且 scan_end - end >= 0.5 且 occluded_exit(boxes) 为真。",
        },
        "m02_child_24fps_full_exit": {
            "valid_bbox_common_s": m02_24["bbox_common_s"],
            "valid_bbox_clip_s": m02_24["bbox_clip_s"],
            "last_any_sample_common_s": m02_24["any_sample_common_s"][1] if m02_24["any_sample_common_s"] else None,
            "last_any_sample_clip_s": m02_24["any_sample_clip_s"][1] if m02_24["any_sample_clip_s"] else None,
            "first_full_empty_common_s": m02_24["first_full_empty_common_s"],
            "first_full_empty_clip_s": m02_24["first_full_empty_clip_s"],
            "fully_exited_before_clip_7s": bool(m02_24["first_full_empty_clip_s"] is not None and m02_24["first_full_empty_clip_s"] <= 7.0),
            "mother_alone_frames_24fps": m02_24["tail_full_empty_frames_24fps"],
            "mother_alone_duration_s": m02_24["tail_full_empty_duration_s"],
        },
        "m02_mother_stay_in_frame": g_stay,
        "m03_child_24fps_exit_tiers": {
            "edge_trigger_common_s": per_camera["m03"]["trigger_common_s"],
            "edge_trigger_clip_s": round(per_camera["m03"]["trigger_common_s"] - 15.0, 2),
            "valid_bbox_4fps_end_common_s": per_camera["m03"]["visible_common_s"][1],
            "valid_bbox_4fps_end_clip_s": per_camera["m03"]["visible_clip_s"][1],
            "valid_bbox_24fps_common_s": m03_24["bbox_common_s"],
            "valid_bbox_24fps_clip_s": m03_24["bbox_clip_s"],
            "last_any_sample_common_s": m03_24["any_sample_common_s"][1] if m03_24["any_sample_common_s"] else None,
            "first_full_empty_common_s": m03_24["first_full_empty_common_s"],
            "first_full_empty_clip_s": m03_24["first_full_empty_clip_s"],
        },
        "m05_decoy_24fps_full_exit": {
            "valid_bbox_common_s": m05_24["bbox_common_s"],
            "valid_bbox_clip_s": m05_24["bbox_clip_s"],
            "any_sample_common_s": m05_24["any_sample_common_s"],
            "any_sample_clip_s": m05_24["any_sample_clip_s"],
            "first_full_empty_common_s": m05_24["first_full_empty_common_s"],
            "first_full_empty_clip_s": m05_24["first_full_empty_clip_s"],
            "tail_full_empty_frames_24fps": m05_24["tail_full_empty_frames_24fps"],
            "tail_empty_duration_s": m05_24["tail_full_empty_duration_s"],
            "fully_exited_left": bool(m05_24["first_full_empty_common_s"] is not None and m05_24["first_full_empty_common_s"] <= 29.0),
            "direction": "右入左出",
        },
        "decoy_leak_check": decoy_leak,
        "m03_m04_raw_covisibility": {
            "common_s": [round(covis_ts[0], 2), round(covis_ts[-1], 2)] if covis_ts else None,
            "duration_s": round(covis_ts[-1] - covis_ts[0], 2) if len(covis_ts) > 1 else 0.0,
            "frames_4fps": len(covis_ts),
        },
        "m04_m05_retrieval_parallel": {
            "m03_trigger_s": m03_trig,
            "m03_full_exit_s": m03_vis[1] if m03_vis else None,
            "m04_retrieved_window_s": m04_ret_window,
            "m04_retrieved_trigger_s": m04_ret_edge,
            "m05_window_s": m05_vis,
            "m03_m04_tail_overlap_s": m03_m04_tail_overlap_s,
            "strict_overlap_s": m04_m05_overlap_s,
            "timeline_group_before_excl_m05": (
                ["m03", "m04", "m05"] if m03_m04_tail_overlap_s > 0 else ["m04", "m05"]
            ),
            "timeline_group_after_excl_m05": (
                ["m03", "m04"] if m03_m04_tail_overlap_s > 0 else ["m04"]
            ),
            "grouping_rule": (
                f"3.1 timeline() 按严格重叠 start < prev_group_end 合并；因 M03 触边({m03_trig:.2f}s)后在 3% 边缘带仍有 "
                f"{m03_m04_tail_overlap_s:.2f}s 尾帧至完全出画({m03_vis[1]:.2f}s)，且 M04 原片共视在 M03 触边时刻({m03_trig:.2f}s)起检即命中，"
                f"故实测 M03/M04/M05 同组（排除 M05 后为 M03/M04 同组）；仅当 M03 触边即末帧(m03.end == m03.edge)时 M03 与 M04 拆为先后两组。"
            ),
        },
        "story_vs_sampled_gaps": story_vs_sampled_gaps,
        "m08_pillar_u_range": [round(min(col_us), 3), round(max(col_us), 3)] if col_us else None,
        "blind_zone_baffle_los_blocked": {
            "m10_to_m12_doorway": m10_to_m12_blocked,
            "m12_to_m10_doorway": m12_to_m10_blocked,
        },
    }


def build_planned_gt() -> dict:
    """Build machine-readable planned GT with exact decimal timestamps (no integer rounding)."""
    events = []
    proof = compute_projection_proof()
    for cam in CAMERAS:
        p = proof["cameras"][cam["id"]]
        for ev in cam["events"]:
            vis = p["visible_common_s"]
            cvis = p["visible_clip_s"]
            events.append(
                {
                    "camera": cam["id"],
                    "camera_name": cam["name"],
                    "floor": cam["floor"],
                    "identity": ev["identity"],
                    "companions": ev["companions"],
                    "start_s": vis[0],
                    "end_s": vis[1],
                    "clip_start_s": cvis[0],
                    "clip_end_s": cvis[1],
                    "first_edge_contact_3pct": p.get("first_edge_contact_3pct"),
                    "actual_exit_trigger_s": p.get("trigger_common_s"),
                    "actual_exit_trigger_clip_s": round(p["trigger_common_s"] - cam["start_s"], 2) if p.get("trigger_common_s") is not None else None,
                    "full_exit_4fps_s": vis[1],
                    "entry": ev["entry"],
                    "exit": ev["exit"],
                    "exit_mode": p["trigger_mode"],
                    "note": ev["note"],
                }
            )
    target_events = [e for e in events if e["identity"] == "target"]
    expected_last = max(target_events, key=lambda e: e["end_s"])
    m12_clip_end = float(CAMERA_BY_ID["m12"]["start_s"] + CLIP_DURATION_S)
    m02_exit_info = proof["m02_child_24fps_full_exit"]
    m05_exit_info = proof["m05_decoy_24fps_full_exit"]
    par_info = proof["m04_m05_retrieval_parallel"]
    gaps = proof["story_vs_sampled_gaps"]
    m05_p = proof["cameras"]["m05"]
    m12_p = proof["cameras"]["m12"]

    return {
        "scene_id": SCENE_ID,
        "scene_name": SCENE_NAME,
        "epoch_iso": EPOCH_ISO,
        "epoch_ts": EPOCH_TS,
        "recommended_seed_camera": "m02",
        "full_story_seed_camera": "m01",
        "recommended_thresholds": RECOMMENDED_THRESHOLDS,
        "recommended_query_windows_s": {
            "alarm_seed_m02": [7.0, m12_clip_end + 1.0],
            "full_story_seed_m01": [0.0, m12_clip_end + 1.0],
            "full_clip_coverage_end_s": m12_clip_end,
            "note": f"完整时间窗须覆盖至 M12 录像末尾（{fmt_clock(m12_clip_end)}，即 {m12_clip_end:.2f}s）及以后，避免截断盲区后的终点片段。",
        },
        "recommended_query_window_s": [0.0, m12_clip_end + 1.0],
        "time_semantics": {
            "exact_decimals": "全部 GT 与文档均精确保留 4fps/24fps 小数秒，不四舍五入取整。",
            "three_exit_tiers": "严格区分三层离画口径：(1) 触边触发(actual_exit_trigger_s，3.1 首次在进入内部后触 3% 边)；(2) 有效框末帧(4fps/24fps 仍满足最小有效框门槛)；(3) 彻底出画(24fps 全空起算点，0/54 采样点起)。",
            "first_touch_vs_exit_trigger": proof["edge_trigger_rule_31"]["direct_trigger_condition"],
            "timeline_grouping_rule": par_info["grouping_rule"],
            "story_vs_sampled_gap_rule": "区分物理剧情盲区时长（扶梯中段 12.0s / 二层盲区 75.0s）与 4fps 实测前后镜头采样间隔（末帧→首帧、触边触发→下一镜头首帧）。",
        },
        "separation_timeline": {
            "mother_stop_s": 10.0,
            "child_separate_s": 11.0,
            "m02_4fps_visible_s": proof["cameras"]["m02"]["visible_common_s"],
            "m02_edge_contact_common_s": proof["cameras"]["m02"]["direct_3pct_edge"]["common_s"],
            "m02_edge_contact_clip_s": proof["cameras"]["m02"]["direct_3pct_edge"]["clip_s"],
            "m02_valid_bbox_24fps_end_common_s": m02_exit_info["valid_bbox_common_s"][1],
            "m02_valid_bbox_24fps_end_clip_s": m02_exit_info["valid_bbox_clip_s"][1],
            "m02_last_any_sample_24fps_common_s": m02_exit_info["last_any_sample_common_s"],
            "m02_first_full_empty_common_s": m02_exit_info["first_full_empty_common_s"],
            "m02_first_full_empty_clip_s": m02_exit_info["first_full_empty_clip_s"],
            "m02_fully_exited_before_clip_7s": m02_exit_info["fully_exited_before_clip_7s"],
            "mother_alone_frames_24fps": m02_exit_info["mother_alone_frames_24fps"],
            "mother_alone_duration_s": m02_exit_info["mother_alone_duration_s"],
            "mother_remains_in_m02": True,
        },
        "expected_target_path": ["m01", "m02", "m03", "m04", "m07", "m08", "m09", "m10", "m12"],
        "expected_parallel_branches": [
            {
                "from": "m02",
                "targets": ["m03", "m06"],
                "retrieval_parallel": False,
                "note": "m03 命中真目标，m06 为无目标负例（不产生并行节点）",
            },
            {
                "from": "m03",
                "targets": ["m04", "m05"],
                "retrieval_parallel": True,
                "timeline_group_before_excl_m05": par_info["timeline_group_before_excl_m05"],
                "timeline_group_after_excl_m05": par_info["timeline_group_after_excl_m05"],
                "m03_trigger_s": par_info["m03_trigger_s"],
                "m03_full_exit_s": par_info["m03_full_exit_s"],
                "m03_m04_tail_overlap_s": par_info["m03_m04_tail_overlap_s"],
                "m04_retrieved_window_s": par_info["m04_retrieved_window_s"],
                "m05_window_s": par_info["m05_window_s"],
                "m04_m05_strict_overlap_s": par_info["strict_overlap_s"],
                "note": f"原片中 M03/M04 共视扶梯前平台（4fps {proof['m03_m04_raw_covisibility']['common_s'][0]:.2f}–{proof['m03_m04_raw_covisibility']['common_s'][1]:.2f}s）；3.1 检索从 M03 触边（{par_info['m03_trigger_s']:.2f}s）起同时查 M04 与 M05，因 M03 触边后至完全出画（{par_info['m03_full_exit_s']:.2f}s）存在 {par_info['m03_m04_tail_overlap_s']:.2f}s 边缘尾帧且 M04 起检即命中，3.1 timeline() 按 start < end 实测将 {par_info['timeline_group_before_excl_m05']} 归为同组（M04/M05 严格重叠 {par_info['strict_overlap_s']:.2f}s），排除 M05 后收敛为 {par_info['timeline_group_after_excl_m05']}；仅当 M03 触边即末帧时 M03 与 M04 拆为先后两组。",
            },
            {
                "from": "m09",
                "targets": ["m10", "m11"],
                "retrieval_parallel": False,
                "note": "m10 进入盲区，m11 为无目标负例（不产生并行节点）",
            },
        ],
        "expected_raw_covisibility": {
            "cameras": ["m03", "m04"],
            "raw_overlap_s": proof["m03_m04_raw_covisibility"]["common_s"],
            "duration_s": proof["m03_m04_raw_covisibility"]["duration_s"],
            "decoy_leak_in_m04": proof["decoy_leak_check"]["m04"],
            "retrieval_behavior": par_info["grouping_rule"],
        },
        "expected_cross_floor_hops": [
            {
                "from": "m04",
                "to": "m07",
                "via": "上行扶梯(1F→2F)",
                "story_total_escalator_s": gaps["escalator_1f_to_2f"]["story_total_ride_s"],
                "story_blind_gap_s": gaps["escalator_1f_to_2f"]["story_blind_gap_s"],
                "board_s": 23.0,
                "m04_exit_trigger_s": gaps["escalator_1f_to_2f"]["m04_exit_trigger_s"],
                "m04_4fps_last_visible_s": gaps["escalator_1f_to_2f"]["m04_4fps_last_visible_s"],
                "m07_4fps_first_visible_s": gaps["escalator_1f_to_2f"]["m07_4fps_first_visible_s"],
                "sampled_interclip_gap_s": gaps["escalator_1f_to_2f"]["sampled_interclip_gap_s"],
                "sampled_trigger_to_next_start_s": gaps["escalator_1f_to_2f"]["sampled_trigger_to_next_start_s"],
            },
            {"from": "m06", "to": "m11", "via": "西直梯(1F与2F)", "story_total_escalator_s": None, "story_blind_gap_s": None},
        ],
        "expected_occluded_exit": {
            "camera": "m08",
            "trigger_mode": "occluded_exit",
            "direct_3pct_edge": False,
            "reappear_after_occlusion": False,
            "last_visible_s": proof["cameras"]["m08"]["visible_common_s"][1],
            "last_bbox_norm": proof["cameras"]["m08"]["last_bbox_norm"],
            "pillar_u_range": proof["m08_pillar_u_range"],
            "next_camera": "m09",
        },
        "expected_long_gap": {
            "from": "m10",
            "to": "m12",
            "story_blind_gap_s": gaps["blind_zone_2f_m10_to_m12"]["story_blind_gap_s"],
            "m10_exit_trigger_s": gaps["blind_zone_2f_m10_to_m12"]["m10_exit_trigger_s"],
            "m10_4fps_last_visible_s": gaps["blind_zone_2f_m10_to_m12"]["m10_4fps_last_visible_s"],
            "m12_4fps_first_visible_s": gaps["blind_zone_2f_m10_to_m12"]["m12_4fps_first_visible_s"],
            "sampled_interclip_gap_s": gaps["blind_zone_2f_m10_to_m12"]["sampled_interclip_gap_s"],
            "sampled_trigger_to_next_start_s": gaps["blind_zone_2f_m10_to_m12"]["sampled_trigger_to_next_start_s"],
            "reason": "2F 卫生间/母婴休息区及中置隔墙盲区",
        },
        "expected_lookalike": {
            "camera": "m05",
            "actor": "decoy",
            "direction": "右入左出",
            "start_s": m05_p["visible_common_s"][0],
            "end_s": m05_p["visible_common_s"][1],
            "exit_trigger_s": m05_p["trigger_common_s"],
            "valid_bbox_24fps_end_s": m05_exit_info["valid_bbox_common_s"][1],
            "last_any_sample_24fps_s": m05_exit_info["any_sample_common_s"][1],
            "first_full_empty_24fps_s": m05_exit_info["first_full_empty_common_s"],
            "tail_full_empty_frames_24fps": m05_exit_info["tail_full_empty_frames_24fps"],
            "tail_empty_duration_s": m05_exit_info["tail_empty_duration_s"],
            "resolution": "人工核对黑色斜挎包与黑鞋后排除 m05，主线收敛至 m04→m07→...",
        },
        "expected_terminal_no_neighbor": {
            "camera": "m12",
            "exit_trigger_s": m12_p["trigger_common_s"],
            "end_s": m12_p["visible_common_s"][1],
            "reason": "右侧进入无监控儿童游乐区，出向邻接为空",
        },
        "expected_last": {
            "camera": expected_last["camera"],
            "camera_name": expected_last["camera_name"],
            "end_s": expected_last["end_s"],
            "clock": fmt_clock(expected_last["end_s"]),
        },
        "events": events,
        "status": "planned",
    }


def build_tracking31_cameras_config() -> dict:
    """Build Tracking 3.1 cameras.json-compatible skeleton (for preview/validation)."""
    ids = {cam["id"]: uuid5(NAMESPACE_URL, f"tracking31/{SCENE_ID}/{cam['id']}").hex for cam in CAMERAS}
    cfg = {}
    for cam in CAMERAS:
        uid = ids[cam["id"]]
        cfg[uid] = {
            "camera_id": cam["id"],
            "name": cam["name"],
            "floor": cam["floor"],
            "recorded_at": EPOCH_TS + cam["start_s"],
            "duration": CLIP_DURATION_S,
            "media": uid,
            "neighbors": [ids[n] for n in cam["neighbors"]],
        }
    return {"camera_ids": ids, "cameras": cfg}


def export_configs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gt-planned.json").write_text(
        json.dumps(build_planned_gt(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "cameras-planned.json").write_text(
        json.dumps(build_tracking31_cameras_config(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    local_dir = out_dir / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "projection_proof.json").write_text(
        json.dumps(compute_projection_proof(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    export_configs(base)
    print(f"Exported gt-planned.json, cameras-planned.json, and local/projection_proof.json to {base}")
