"""Machine-readable schema, 3D geometry, camera topology, timeline, and planned GT
for the complex 2-floor shopping mall missing-child scenario (`商场走失`).

Single source of truth shared by:
- 场景设计.md (human-readable specification)
- build_mall_blender.py (Blender 3D scene modeling and empty-room renders)
- draw_floorplan.py (2-floor top-down overview map with FOV cones, adjacency, routes)
- 视频提示词.md / 画面说明 (frame descriptions and video generation prompts)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

SCENE_ID = "mall_missing_child"
SCENE_NAME = "星悦广场两层商场儿童走失场景"
EPOCH_ISO = "2026-01-01T10:00:00+08:00"
EPOCH_TS = datetime.fromisoformat(EPOCH_ISO).timestamp()
CLIP_DURATION_S = 10.0

# Right-handed world coordinates in meters: +X East, +Y North, +Z Up.
# Origin (0, 0, 0) is the center of the 1F atrium floor.
BUILDING = {
    "width_x": 48.0,        # X in [-24, +24]
    "depth_y": 36.0,        # Y in [-18, +18]
    "floor1_z": 0.0,
    "floor1_ceiling_z": 4.6,
    "slab_thickness": 0.4,
    "floor2_z": 5.0,
    "floor2_ceiling_z": 9.2,
    "skylight_z": 10.0,
    "atrium": {"x0": -9.0, "x1": 9.0, "y0": -6.0, "y1": 6.0},
    "escalator_up": {
        "x_center": 10.5,
        "width": 1.2,
        "y_start": -1.5,
        "y_end": -11.5,
        "z_start": 0.0,
        "z_end": 5.0,
        "travel_s": 12,
    },
    "escalator_down": {
        "x_center": 12.1,
        "width": 1.2,
        "y_start": -11.5,
        "y_end": -1.5,
        "z_start": 5.0,
        "z_end": 0.0,
    },
    "elevators": [
        {"name": "直梯1", "x": -22.0, "y": -1.6, "width": 1.4, "height": 2.3},
        {"name": "直梯2", "x": -22.0, "y": 1.6, "width": 1.4, "height": 2.3},
    ],
}

ACTORS = {
    "target": {
        "code": "T",
        "role": "走失儿童（目标）",
        "description": (
            "虚构7岁男童，身高约1.22米，短黑发，穿亮黄色连帽防风外套、"
            "深蓝色牛仔长裤、白色运动鞋，背一个醒目的红色小双肩包。"
        ),
        "reference_file": "target_child_ref.png",
    },
    "guardian": {
        "code": "G",
        "role": "同行家属（母亲）",
        "description": (
            "虚构30余岁成年女性，长黑发扎马尾，穿米白色长袖针织开衫、"
            "浅卡其色直筒长裤、棕色平底鞋，肩背棕色托特包，左手提浅蓝色纸质购物袋。"
        ),
        "reference_file": "guardian_mother_ref.png",
    },
    "decoy": {
        "code": "D",
        "role": "相似衣着干扰男童",
        "description": (
            "虚构7岁男童，身高体型与目标相近，短黑发，同样穿亮黄色连帽防风外套和深蓝色长裤，"
            "但背黑色斜挎小包（无红色双肩包）、穿黑色运动鞋。"
        ),
        "reference_file": "decoy_child_ref.png",
    },
}

# 12 cameras covering 1F (m01-m06) and 2F (m07-m12).
# Sensor width in Blender is 36mm equivalent:
#   lens_mm=19~20 => ~84-87 deg HFOV (2.8mm security dome on 1/2.8" sensor)
#   lens_mm=22~24 => ~73-78 deg HFOV (3.6-4.0mm corridor bullet/dome)
CAMERAS = [
    {
        "id": "m01",
        "name": "1F-南主入口M01",
        "floor": "1F",
        "type": "2.8mm广角半球",
        "pos": (4.0, -12.2, 3.6),
        "look_at": (-0.5, -16.5, 1.1),
        "lens_mm": 20.0,
        "start_s": 0,
        "neighbors": ["m02"],
        "shared_with": None,
        "coverage": "覆盖南主入口玻璃大门内侧与门厅向北进入中庭的主动线；盲区为门外广场及东侧柱后。",
        "crowd": "低密度：1名穿灰色夹克的普通成年路人从门厅远端走过，不遮挡目标。",
        "events": [
            {
                "identity": "target",
                "companions": ["guardian"],
                "start_s": 1,
                "end_s": 7,
                "entry": "左",
                "exit": "右",
                "note": "男童 T 与母亲 G 并肩从南主入口进入，片内 1 秒从画面左侧入画，自然步行至片内 7 秒从画面右侧触边出画，进入 1F 西南通道。",
            }
        ],
        "capabilities": ["单链路起点", "家属同行入场"],
    },
    {
        "id": "m02",
        "name": "1F-中庭西侧M02",
        "floor": "1F",
        "type": "2.8mm广角半球",
        "pos": (-13.5, -10.5, 3.6),
        "look_at": (-4.5, -6.0, 1.1),
        "lens_mm": 20.0,
        "start_s": 6,
        "neighbors": ["m03", "m06"],
        "shared_with": None,
        "coverage": "覆盖西南角精品服装店橱窗促销区及通往中庭中央与西走廊的通道；盲区为服装店内部货架后。",
        "crowd": "中低密度：服装店门口1名店员/顾客，通道远端1名深色外套路人。",
        "events": [
            {
                "identity": "target",
                "companions": ["guardian"],
                "start_s": 8,
                "end_s": 15,
                "entry": "左",
                "exit": "右",
                "note": "【走失现场 & 报警起点】片内 2 秒（共同 00:08）T 与母亲 G 从左侧入画；片内 4 秒 G 停在左侧服装店促销架前转身挑衣，片内 5 秒（共同 00:11）T 独自向右跑向中庭东侧，片内 9 秒（共同 00:15）从画面右侧触边出画；G 仍在原地未察觉。",
            }
        ],
        "capabilities": ["走失发生点", "报警推荐起查起点", "并行分支触发(m03/m06)"],
    },
    {
        "id": "m03",
        "name": "1F-中庭东侧M03",
        "floor": "1F",
        "type": "2.8mm广角半球",
        "pos": (1.5, -5.5, 3.8),
        "look_at": (9.5, -0.5, 1.1),
        "lens_mm": 20.0,
        "start_s": 14,
        "neighbors": ["m04", "m05"],
        "shared_with": "m04",
        "coverage": "覆盖中庭东半区、东侧服务台边缘、上行扶梯前平台西段及东通道口；与 M04 共视扶梯前平台。",
        "crowd": "中密度：中庭远端2名普通成年路人缓慢经过，不遮挡目标。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 16,
                "end_s": 22,
                "entry": "左",
                "exit": "右",
                "note": "片内 2 秒（共同 00:16）男童 T 独自从左侧入画穿越中庭东侧，片内 5–8 秒（共同 00:19–00:22）进入与 M04 共视的扶梯前平台，片内 8 秒（共同 00:22）从右侧触边出画。",
            }
        ],
        "capabilities": ["单链路接力", "并行共视分支触发(m04/m05)", "相似衣着分支入口"],
    },
    {
        "id": "m04",
        "name": "1F-上行扶梯口M04",
        "floor": "1F",
        "type": "3.6mm平台半球",
        "pos": (13.5, 4.5, 3.6),
        "look_at": (9.5, -2.5, 1.2),
        "lens_mm": 22.0,
        "start_s": 18,
        "neighbors": ["m07"],
        "shared_with": "m03",
        "coverage": "从东北向西南对向俯视扶梯前平台与1F→2F上行扶梯踏步入口；与 M03 共视约5米平台，盲区为扶梯中上段。",
        "crowd": "低密度：1名普通路人在扶梯旁下行口经过，不干扰主线。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 19,
                "end_s": 25,
                "entry": "右",
                "exit": "左",
                "note": "【共视重叠 + 跨楼层起点】片内 1 秒（共同 00:19）T 从右侧（与 M03 相对视角）步入共视平台，00:19–00:22 与 M03 同步拍到 T；片内 5 秒踏上向南上行的自动扶梯，片内 7 秒（共同 00:25）随扶梯从左侧触边出画上往 2F。",
            }
        ],
        "capabilities": ["共视并行分支(与m03重叠3秒)", "跨楼层扶梯起点(1F→2F)"],
    },
    {
        "id": "m05",
        "name": "1F-东通道口M05",
        "floor": "1F",
        "type": "2.8mm通道半球",
        "pos": (15.5, 2.6, 3.4),
        "look_at": (22.5, -0.5, 1.1),
        "lens_mm": 19.0,
        "start_s": 20,
        "neighbors": [],
        "shared_with": None,
        "coverage": "覆盖1F东通道（中庭东侧通往地铁商业连廊大门）；东侧大门外为无监控连廊。",
        "crowd": "低密度：通道远端1名深蓝外套路人迎面走过。",
        "events": [
            {
                "identity": "decoy",
                "companions": [],
                "start_s": 23,
                "end_s": 28,
                "entry": "右",
                "exit": "左",
                "note": "【相似衣着干扰】片内 3 秒（共同 00:23）干扰男童 D（同款亮黄外套+深蓝裤，但背黑色斜挎包、穿黑鞋）从右侧入画，片内 8 秒（共同 00:28）从左侧触边走向地铁连廊出口。无真目标 T，用于验证 3.1 相似衣着排查与人工排除。",
            }
        ],
        "capabilities": ["相似衣着干扰分支", "人工排除收敛"],
    },
    {
        "id": "m06",
        "name": "1F-西直梯厅M06",
        "floor": "1F",
        "type": "2.8mm广角半球",
        "pos": (-14.3, 3.6, 3.4),
        "look_at": (-20.5, -1.0, 1.2),
        "lens_mm": 20.0,
        "start_s": 14,
        "neighbors": ["m11"],
        "shared_with": None,
        "coverage": "覆盖1F西侧两部直梯门与候梯厅全貌；盲区为直梯轿厢内部。",
        "crowd": "低密度：仅1名穿深灰大衣的成年路人在电梯前静候，全程无目标儿童。",
        "events": [],
        "capabilities": ["负例分支(m02西邻无目标)", "直梯跨层邻接(1F→2F)"],
    },
    {
        "id": "m07",
        "name": "2F-扶梯到达口M07",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (13.5, -15.0, 8.4),
        "look_at": (8.5, -10.5, 6.1),
        "lens_mm": 20.0,
        "start_s": 35,
        "neighbors": ["m08"],
        "shared_with": None,
        "coverage": "覆盖2F东南上行扶梯到达平台及转向2F南回廊的拐角；盲区为扶梯中段及东侧墙角。",
        "crowd": "低密度：1名普通路人在平台北侧走向东回廊，不遮挡目标。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 37,
                "end_s": 42,
                "entry": "右",
                "exit": "左",
                "note": "【跨楼层落点】距离开 M04 经过 12 秒扶梯运行，片内 2 秒（共同 00:37）男童 T 从右侧扶梯到达口走出，沿平台转向西侧，片内 7 秒（共同 00:42）从画面左侧触边出画进入 2F 南回廊。",
            }
        ],
        "capabilities": ["跨楼层落点(1F→2F扶梯12秒)"],
    },
    {
        "id": "m08",
        "name": "2F-南回廊M08",
        "floor": "2F",
        "type": "2.8mm回廊半球",
        "pos": (1.5, -6.2, 8.4),
        "look_at": (-2.5, -10.5, 6.1),
        "lens_mm": 19.0,
        "start_s": 41,
        "neighbors": ["m09"],
        "shared_with": None,
        "coverage": "俯视2F南回廊中段（北侧为中庭玻璃护栏，中段有一根结构立柱，南侧为餐饮/母婴店铺橱窗）。",
        "crowd": "中密度：1名穿深色外套的成年路人自西向东迎面经过立柱处，造成约1秒短暂遮挡。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 43,
                "end_s": 49,
                "entry": "左",
                "exit": "右",
                "note": "【遮挡出画测试】片内 2 秒（共同 00:43）男童 T 从左侧入画向西步行；片内 5–6 秒（共同 00:46–00:47）经过回廊立柱并与迎面成年路人错身被短暂遮挡约 1 秒；随后重新清晰可见，片内 8 秒（共同 00:49）从画面右侧触边出画。",
            }
        ],
        "capabilities": ["遮挡后重现", "遮挡出画边缘触发"],
    },
    {
        "id": "m09",
        "name": "2F-西回廊岔口M09",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (-9.8, -5.2, 8.4),
        "look_at": (-12.5, 4.5, 6.1),
        "lens_mm": 20.0,
        "start_s": 48,
        "neighbors": ["m10", "m11"],
        "shared_with": None,
        "coverage": "覆盖2F西回廊南北向通道及西侧直梯厅入口岔口、北端卫生间通道口；盲区为直梯厅内与卫生间拐角后。",
        "crowd": "低密度：1名路人从西侧直梯厅走出向南行进。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 50,
                "end_s": 55,
                "entry": "左",
                "exit": "右",
                "note": "【2F并行分支点】片内 2 秒（共同 00:50）男童 T 从近景左下/左侧入画，经过西直梯厅岔口未拐入直梯，继续向北偏右走向卫生间通道口，片内 7 秒（共同 00:55）从画面右侧/右上触边出画。",
            }
        ],
        "capabilities": ["2F并行分支触发(m10/m11)"],
    },
    {
        "id": "m10",
        "name": "2F-卫生间通道M10",
        "floor": "2F",
        "type": "3.6mm通道半球",
        "pos": (-13.5, 11.4, 8.3),
        "look_at": (-7.5, 14.5, 6.1),
        "lens_mm": 22.0,
        "start_s": 54,
        "neighbors": ["m12"],
        "shared_with": None,
        "coverage": "覆盖2F西北侧卫生间与母婴休息区前通道；通道东端尽头拐入无监控饮水/休息连廊盲区。",
        "crowd": "极低密度：空场为主，无遮挡。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 56,
                "end_s": 60,
                "entry": "左",
                "exit": "右",
                "note": "【进入长时间盲区】片内 2 秒（共同 00:56）男童 T 从左侧入画走入卫生间通道，片内 6 秒（共同 01:00）从右侧拐入无监控饮水/母婴休息区盲区，此后在盲区停留约 75 秒。",
            }
        ],
        "capabilities": ["盲区消失入口", "长时间消失起点(75秒间隔)"],
    },
    {
        "id": "m11",
        "name": "2F-西直梯厅M11",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (-14.3, 3.6, 8.4),
        "look_at": (-20.5, -1.0, 6.2),
        "lens_mm": 20.0,
        "start_s": 54,
        "neighbors": ["m06"],
        "shared_with": None,
        "coverage": "覆盖2F西侧两部直梯门与候梯厅全貌（与 1F M06 上下对齐）；盲区为轿厢内部。",
        "crowd": "低密度：仅1名穿米色风衣的成年女性候梯，全程无目标儿童。",
        "events": [],
        "capabilities": ["2F负例分支(m09西邻无目标)", "直梯跨层邻接(2F→1F)"],
    },
    {
        "id": "m12",
        "name": "2F-儿童区入口M12",
        "floor": "2F",
        "type": "2.8mm广角半球",
        "pos": (5.5, 11.5, 8.4),
        "look_at": (13.0, 14.0, 6.1),
        "lens_mm": 19.0,
        "start_s": 133,
        "neighbors": [],
        "shared_with": None,
        "coverage": "覆盖2F北侧东段走廊及东侧“奇趣儿童游乐区”彩色拱门入口；游乐区内部为无监控区域（无出向邻居）。",
        "crowd": "低密度：1名推空婴儿车的路人在走廊远端经过。",
        "events": [
            {
                "identity": "target",
                "companions": [],
                "start_s": 135,
                "end_s": 140,
                "entry": "左",
                "exit": "右",
                "note": "【75秒长间隔重现 + 触边无邻居终点】在盲区消失 75 秒后，片内 2 秒（共同 02:15）男童 T 从左侧连廊口重新出现，快步走向右侧儿童游乐区彩色拱门，片内 7 秒（共同 02:20）从右侧触边进入游乐区。M12 无出向邻居，3.1 报告触边无邻居，最后出现锁定为 M12（10:02:20）。",
            }
        ],
        "capabilities": ["长时间消失后再出现(75秒)", "触边无邻居终点", "最终出现位置"],
    },
]

CAMERA_BY_ID = {cam["id"]: cam for cam in CAMERAS}


def fmt_clock(offset_s: int) -> str:
    """Format offset seconds from 10:00:00 as MM:SS."""
    return f"{offset_s // 60:02d}:{offset_s % 60:02d}"


def camera_yaw_pitch_deg(cam: dict) -> tuple[float, float]:
    """Return (yaw_deg_from_east_ccw, pitch_deg_down) from pos -> look_at."""
    px, py, pz = cam["pos"]
    tx, ty, tz = cam["look_at"]
    dx, dy, dz = tx - px, ty - py, tz - pz
    horiz = math.hypot(dx, dy)
    yaw = math.degrees(math.atan2(dy, dx))
    pitch = math.degrees(math.atan2(-dz, horiz))
    return round(yaw, 1), round(pitch, 1)


def hfov_deg(lens_mm: float, sensor_width_mm: float = 36.0) -> float:
    return round(math.degrees(2.0 * math.atan(sensor_width_mm / (2.0 * lens_mm))), 1)


def build_planned_gt() -> dict:
    """Build machine-readable planned GT compatible with Tracking 3.1 evaluation."""
    events = []
    for cam in CAMERAS:
        for ev in cam["events"]:
            events.append(
                {
                    "camera": cam["id"],
                    "camera_name": cam["name"],
                    "floor": cam["floor"],
                    "identity": ev["identity"],
                    "companions": ev["companions"],
                    "start_s": ev["start_s"],
                    "end_s": ev["end_s"],
                    "clip_start_s": ev["start_s"] - cam["start_s"],
                    "clip_end_s": ev["end_s"] - cam["start_s"],
                    "entry": ev["entry"],
                    "exit": ev["exit"],
                    "note": ev["note"],
                }
            )
    target_events = [e for e in events if e["identity"] == "target"]
    expected_last = max(target_events, key=lambda e: e["end_s"])
    return {
        "scene_id": SCENE_ID,
        "scene_name": SCENE_NAME,
        "epoch_iso": EPOCH_ISO,
        "epoch_ts": EPOCH_TS,
        "recommended_seed_camera": "m02",
        "full_story_seed_camera": "m01",
        "recommended_query_window_s": [0, 145],
        "expected_target_path": ["m01", "m02", "m03", "m04", "m07", "m08", "m09", "m10", "m12"],
        "expected_parallel_branches": [
            {"from": "m02", "targets": ["m03", "m06"], "note": "m03命中真目标，m06为负例"},
            {"from": "m03", "targets": ["m04", "m05"], "note": "m04与m03共视重叠(00:19-00:22)；m05为相似衣着干扰D"},
            {"from": "m09", "targets": ["m10", "m11"], "note": "m10进入盲区，m11为负例"},
        ],
        "expected_cross_floor_hops": [
            {"from": "m04", "to": "m07", "via": "上行扶梯(1F→2F)", "gap_s": 12},
            {"from": "m06", "to": "m11", "via": "西直梯(1F↔2F)", "gap_s": None},
        ],
        "expected_long_gap": {
            "from": "m10",
            "to": "m12",
            "leave_s": 60,
            "reappear_s": 135,
            "gap_s": 75,
            "reason": "2F卫生间/母婴休息区及北连廊无监控盲区",
        },
        "expected_lookalike": {
            "camera": "m05",
            "start_s": 23,
            "end_s": 28,
            "actor": "decoy",
            "resolution": "人工排除m05后主线收敛至m04→m07→...",
        },
        "expected_terminal_no_neighbor": {
            "camera": "m12",
            "exit_s": 140,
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


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    export_configs(base)
    print(f"Exported gt-planned.json and cameras-planned.json to {base}")
