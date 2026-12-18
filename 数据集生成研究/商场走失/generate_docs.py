"""Generate consistent human-readable documents from `scenes.py`:
- 画面说明.md (per-camera empty-frame composition + timeline of who appears and entry/exit sides)
- 视频提示词.md (per-camera video generation prompts + character reference prompts + retry notes; NO videos generated here)
- 审阅总览.md (one-page user review overview embedding floorplan + 12 realistic first-frame thumbnails + design trade-offs)
"""

from __future__ import annotations

from pathlib import Path

from scenes import (
    ACTORS,
    CAMERAS,
    EPOCH_ISO,
    SCENE_NAME,
    camera_yaw_pitch_deg,
    fmt_clock,
    hfov_deg,
)

REALISM_LINE = (
    "人物须像真实安防监控录像中的真人，体态、步态和服装自然日常，避免卡通、摆拍和广告感，避免看向镜头。"
)


def make_frame_prompt(cam: dict) -> str:
    shared_note = ""
    if cam["id"] == "m04":
        shared_note = (
            "同时附带 M03 机位已生成的写实首帧作为共视参考：本机位（M04）从东北角朝西南对向俯视同一块扶梯前平台，"
            "必须保持与 M03 完全一致的浅色地砖纹理、不锈钢玻璃扶梯、灰白石材立柱和周边店铺色调，"
            "严格按本机位 Blender 渲染图的透视与遮挡构图，禁止镜像翻转或重新布置场地。"
        )
    return (
        f"将附件中的 Blender 3D 建筑渲染图转化为高度写实的中国现代室内购物中心（星悦广场）固定安防监控空场首帧。"
        f"机位：{cam['name']}（{cam['type']}，固定高位斜俯拍，16:9）。"
        f"严格锁定附件渲染图的建筑结构、墙体、立柱、扶梯/门框/橱窗位置与镜头透视，不得增删建筑结构或改变相机视角。"
        f"细化真实商业材质：微反光浅米灰抛光地砖、现代吊顶筒灯与灯带、玻璃护栏反光、真实商铺橱窗与室内陈列（不要出现真实知名品牌文字或清晰人脸广告）、"
        f"轻微监控广角镜头质感与轻度 H.264 压缩感，自然商业日光色温照明。画面必须完全无人（空场），"
        f"画面右上角留出干净区域给后期叠加时钟水印，不绘制任何监控文字、时间码或水印。{shared_note}"
    )


def make_video_prompt(cam: dict) -> str:
    events = cam["events"]
    if not events:
        action = (
            f"全程无目标儿童出现。{cam['crowd']}"
            "普通路人自然停留或缓慢走过，画面其余时间保持平静空场。"
        )
    else:
        ev = events[0]
        clip_s = ev["start_s"] - cam["start_s"]
        clip_e = ev["end_s"] - cam["start_s"]
        actor_key = ev["identity"]
        actor_desc = ACTORS[actor_key]["description"]
        comp_desc = ""
        if ev["companions"]:
            comp_desc = "同行人物：" + "；".join(ACTORS[c]["description"] for c in ev["companions"]) + "。"
        action = (
            f"片内 {clip_s} 秒从画面{ev['entry']}侧入画，片内 {clip_e} 秒从画面{ev['exit']}侧触边出画，前后保持空场。"
            f"主角人物：{actor_desc}{comp_desc}"
            f"具体动作：{ev['note']}"
            f"背景人群：{cam['crowd']}"
        )
    shared = (
        "对照 M03 共视平台，保持同一地砖纹理、扶梯护栏与立柱位置全片稳定。"
        if cam["id"] == "m04"
        else ""
    )
    return (
        f"室内购物中心（星悦广场），机位 {cam['name']}（{cam['type']}）。16:9，固定高位斜俯拍安防摄像头，"
        f"以附件写实空场首帧作为第 0 秒背景，严格锁定镜头、建筑结构、照明与透视，无运镜、无切镜、无缩放。"
        f"附有人物参考图时严格复用同一服装、背包、鞋色与体型。{action}{shared}"
        f"{REALISM_LINE}生成单段 10 秒录像，全程无声，不绘制时间戳或监控文字。"
    )


def build_frame_descriptions_md() -> str:
    lines = [
        f"# {SCENE_NAME} · 各摄像头画面说明",
        "",
        f"共同时间起点：`{EPOCH_ISO}`（每路录像计划约 10 秒；左右均指监控观察者视角）。",
        "每台摄像头均以 Blender 3D 模型渲染的空场视角图（`local/renders/mXX_render.png`）作为几何与构图锚点，再经图像生成模型转为写实监控空场首帧（`local/frames/mXX_frame.png`）。",
        "",
    ]
    for cam in CAMERAS:
        cid = cam["id"]
        yaw, pitch = camera_yaw_pitch_deg(cam)
        fov = hfov_deg(cam["lens_mm"])
        nb = "、".join(n.upper() for n in cam["neighbors"]) if cam["neighbors"] else "无（终点/外部盲区）"
        lines.extend(
            [
                f"## {cid.upper()} · {cam['name']}（{cam['floor']}）",
                "",
                f"- **安装参数**：坐标 `{cam['pos']}`，朝向 `{cam['look_at']}`（方位 `{yaw}°`，俯角 `{pitch}°`），{cam['type']}（等效 `{cam['lens_mm']}mm`，HFOV `{fov}°`）",
                f"- **录像时段**：共同时间 `{fmt_clock(cam['start_s'])} – {fmt_clock(cam['start_s'] + 10)}` | **出向邻接**：{nb}",
                f"- **视野覆盖与盲区**：{cam['coverage']}",
                f"- **人群密度**：{cam['crowd']}",
                f"- **验证能力**：{'、'.join(cam['capabilities'])}",
                f"- **本地资产**：Blender 渲染图 `local/renders/{cid}_render.png` ｜ 写实首帧 `local/frames/{cid}_frame.png`",
                "",
                "**剧情画面说明（各时刻出现人物与进出方向）**：",
            ]
        )
        if not cam["events"]:
            lines.append(f"- 本路为**负例机位**（无走失儿童 T 出现）。仅出现背景普通路人：{cam['crowd']}")
        else:
            for ev in cam["events"]:
                cs = ev["start_s"] - cam["start_s"]
                ce = ev["end_s"] - cam["start_s"]
                who = ACTORS[ev["identity"]]["role"]
                if ev["companions"]:
                    who += " + " + "、".join(ACTORS[c]["role"] for c in ev["companions"])
                lines.append(
                    f"- **共同时间 `{fmt_clock(ev['start_s'])}–{fmt_clock(ev['end_s'])}`（片内 `{cs}s–{ce}s`）**："
                    f"出现 **{who}**，从画面 **{ev['entry']}侧入画**，向 **{ev['exit']}侧触边出画**。{ev['note']}"
                )
        lines.append("")
    return "\n".join(lines)


def build_video_prompts_md() -> str:
    lines = [
        f"# {SCENE_NAME} · 首帧与视频生成提示词（审阅定稿前暂不生成视频）",
        "",
        "> **当前阶段说明**：本阶段已完成 Blender 3D 建模、12 路空场视角渲染与 12 路写实监控空场首帧。**视频生成待用户审阅总览与首帧确认后再执行。**",
        "",
        "## 一、人物参考图提示词（视频生成前准备，共 3 张）",
        "",
        "全部人物为虚构角色，不使用真实人物照片。每张图生成正面+背面并列全身参考图，确保跨 12 路机位服装、背包与鞋色一致。",
        "",
    ]
    for idx, (key, actor) in enumerate(ACTORS.items(), 1):
        lines.extend(
            [
                f"### 1.{idx} {actor['role']}（`{actor['code']}`）→ `local/references/{actor['reference_file']}`",
                "",
                f"提示词：「生成虚构人物全身参考图，正面与背面并列，纯浅灰背景，服装颜色、背包和鞋前后完全一致。{actor['description']}{REALISM_LINE}」",
                "",
            ]
        )

    lines.extend(
        [
            "## 二、各路写实空场首帧提示词（已以 Blender 渲染图为构图附件生成）",
            "",
        ]
    )
    for idx, cam in enumerate(CAMERAS, 1):
        cid = cam["id"]
        att = f"`local/renders/{cid}_render.png`"
        if cid == "m04":
            att += "、`local/frames/m03_frame.png`（共视一致性参考）"
        lines.extend(
            [
                f"### 2.{idx} {cid.upper()} · {cam['name']} → `local/frames/{cid}_frame.png`",
                "",
                f"- **上传附件**：{att}",
                f"- **提示词**：「{make_frame_prompt(cam)}」",
                "",
            ]
        )

    lines.extend(
        [
            "## 三、各路视频生成提示词（待用户审阅通过后用 Gemini Ultra 执行，共 12 段 10 秒视频）",
            "",
            "执行建议：在 Gemini Ultra（默认多模态档 `4 Neon`）逐段新建聊天 → `Upload & tools → Create video`（16:9, 10s），上传对应首帧与人物参考图后提交；成片按 0.5–1s 抽帧验片，不合格保留原件并附重试句最多重试 2 次。",
            "",
        ]
    )
    for idx, cam in enumerate(CAMERAS, 1):
        cid = cam["id"]
        atts = [f"`local/frames/{cid}_frame.png`"]
        if cam["events"]:
            ev = cam["events"][0]
            atts.append(f"`local/references/{ACTORS[ev['identity']]['reference_file']}`")
            for comp in ev["companions"]:
                atts.append(f"`local/references/{ACTORS[comp]['reference_file']}`")
        lines.extend(
            [
                f"### 3.{idx} {cid.upper()} · {cam['name']} → `local/videos/{cid}_video.mp4`",
                "",
                f"- **录像时段**：共同时间 `{fmt_clock(cam['start_s'])} – {fmt_clock(cam['start_s'] + 10)}`",
                f"- **上传附件**：{'、'.join(atts)}",
                f"- **提示词**：「{make_video_prompt(cam)}」",
                "- **验片要点**：镜头与首帧背景完全锁定无漂移；入出画方向与触边时刻符合剧情表；人物服装/背包/鞋与参考图一致；无切镜、无文字水印。",
                "- **重试补充句**：「从原附件重新生成，严格锁定首帧监控视角与建筑结构，按原提示词落实人物数量、衣着背包特征、入出画方向与触边秒数，确保出画前清晰触及画面边缘。」",
                "",
            ]
        )
    return "\n".join(lines)


def build_review_overview_md(base_dir: Path) -> str:
    frames_dir = base_dir / "local" / "frames"
    lines = [
        f"# {SCENE_NAME} · 用户审阅一页总览（视频生成前）",
        "",
        "本页汇总两层商场儿童走失场景的**平面总图、12 路机位写实空场首帧、核心剧情与 3.1 验证覆盖、设计取舍及视频生成额度估算**，供审阅确认后再启动视频生成。",
        "",
        "## 1. 场景一图看懂（双层俯视平面总图）",
        "",
        "![星悦广场双层俯视平面总图](local/floorplan_overview.png)",
        "",
        "- **剧情主线**：母亲 `G` 与 7 岁男童 `T`（亮黄外套、深蓝裤、**红色双肩包**、白鞋）于 `10:00:01` 从 `M01` 入场；`10:00:10` 在 `M02` 西南服装店门口走失；`T` 独自经 `M03`（中庭东）与 `M04`（上行扶梯口，与 `M03` 共视重叠 3 秒）乘扶梯跨层至 2F `M07`（12 秒后到达）；经 `M08`（南回廊立柱+路人遮挡 1 秒）→ `M09`（西回廊岔口）→ `M10`（卫生间通道）进入无监控休息区**消失 75 秒**；`10:02:15` 在 `M12`（2F 儿童区入口）重现并于 `10:02:20` 走入无监控游乐区（**触边无邻居，最后出现锁定为 `M12`**）。",
        "- **干扰与负例**：`M05`（1F 东通道）出现相似衣着男童 `D`（同款亮黄外套+深蓝裤，但**黑色斜挎包+黑鞋**），人工排除后收敛；`M06`（1F 西直梯厅）与 `M11`（2F 西直梯厅）为真实垂直交通邻接负例。",
        "",
        "## 2. 12 路摄像头写实首帧缩略与剧情摘要",
        "",
        "| 机位 | 写实监控首帧（基于 Blender 渲染图生成） | 剧情时刻 / 验证点 |",
        "| --- | --- | --- |",
    ]
    for cam in CAMERAS:
        cid = cam["id"]
        frame_rel = f"local/frames/{cid}_frame.png"
        render_rel = f"local/renders/{cid}_render.png"
        img_rel = frame_rel if (frames_dir / f"{cid}_frame.png").exists() else render_rel
        caps = "、".join(cam["capabilities"])
        if cam["events"]:
            ev = cam["events"][0]
            timing = f"`{fmt_clock(ev['start_s'])}–{fmt_clock(ev['end_s'])}` ({ev['entry']}入→{ev['exit']}出)"
        else:
            timing = "无目标（仅普通路人）"
        lines.append(
            f"| **{cid.upper()}**<br>{cam['name']}<br>`{fmt_clock(cam['start_s'])}` 起 | "
            f"![{cid.upper()}]({img_rel}) | "
            f"**{timing}**<br>{caps} |"
        )

    lines.extend(
        [
            "",
            "## 3. 关键设计取舍",
            "",
            "1. **机位规模取 12 路（1F 6 路 + 2F 6 路）**：在任务建议的 8–16 路中取中位，既完整覆盖中庭、双层扶梯、双层直梯、商铺、东通道、卫生间盲区与儿童游乐区，又把后续视频生成总量控制在 12 段（含重试约 15–18 次调用）。",
            "2. **3D 建筑白模先行锁定几何**：先用 Blender 按真实尺度（48m×36m，1F 5m、2F 4.5m，26.6°标准扶梯）建出 2 层商场与 12 路真实安防镜头，再以渲染图为构图附件转写实首帧，从根源消除跨机位透视错乱，特别是保证 `M03`/`M04` 共视平台的真实对向视差。",
            "3. **单路 10 秒切片适配 3.1 现状**：沿用 3.1 现有每路单段 10 秒 MP4 + `recorded_at` 共同时钟的设计，通过 `M04→M07`（12 秒扶梯间隔）与 `M10→M12`（75 秒盲区间隔）表达真实长间隔与跨层耗时，无需改动 3.1 代码即可直接导入验收。",
            "4. **强辨识特征 + 精细差异干扰**：走失儿童 `T` 用「亮黄外套 + 红色双肩包 + 白鞋」，干扰者 `D` 用「同款亮黄外套 + 黑色斜挎包 + 黑鞋」，确保 OSNet 会把 `M05` 拉入候选队列（真考相似衣着），同时操作员肉眼可 1 秒准确排除。",
            "",
            "## 4. 下一步视频生成量与 Gemini Ultra 额度估算",
            "",
            "- **待生成人物参考图**：3 张（走失儿童 `T`、母亲 `G`、干扰男童 `D`；若用 Gemini Ultra 生图几乎不占视频额度，或用 ChatGPT 生图约耗 5 小时额度 ~5–8%）。",
            "- **待生成视频段数**：**12 段**（每路 1 段 10 秒 1280×720 16:9 视频）。按此前 5 场 15 段实测经验（单次通过率 ~75–80%，不合格最多重试 2 次），预计实际需调用 **15–18 次** Gemini Ultra 视频生成。",
            "- **Gemini Ultra 额度与耗时估算**：按 `数据集生成研究/README.md` 实测数据，Gemini Ultra（`4 Neon` 档）单日连续生成 11 段未触限，单段耗时约 85–125 秒；**12 段主片（15–18 次调用）预计分 1–2 天完成，累计纯生成耗时约 25–38 分钟**，远低于 Ultra 月度/日度上限。",
            "",
            "## 5. 相关文档索引",
            "",
            "- 场景设计详版：[场景设计.md](场景设计.md)",
            "- 机器可读配置与 GT：[scenes.py](scenes.py) / [gt-planned.json](gt-planned.json) / [cameras-planned.json](cameras-planned.json)",
            "- 12 路画面说明：[画面说明.md](画面说明.md)",
            "- 首帧与视频提示词：[视频提示词.md](视频提示词.md)",
            "- Blender 建模脚本：[build_mall_blender.py](build_mall_blender.py)（3D 工程留本地 `local/mall_scene.blend`）",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    (base_dir / "画面说明.md").write_text(build_frame_descriptions_md(), encoding="utf-8")
    (base_dir / "视频提示词.md").write_text(build_video_prompts_md(), encoding="utf-8")
    (base_dir / "审阅总览.md").write_text(build_review_overview_md(base_dir), encoding="utf-8")
    print("Generated 画面说明.md, 视频提示词.md, 审阅总览.md")


if __name__ == "__main__":
    main()
