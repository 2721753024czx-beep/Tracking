"""Generate consistent human-readable documents and local/frame_prompts.json from `scenes.py`:
- 画面说明.md (per-camera empty-frame composition + projection proof + timeline)
- 视频提示词.md (2 required character refs + optional mother ref note + 12 frame prompts + 12 clean video prompts with ZERO evaluation jargon)
- 审阅总览.md (one-page review overview embedding floorplan + projection proof + 12 camera previews + dual-threshold protocol)
- local/frame_prompts.json (structured inputs for ego Gemini Ultra frame generation)
"""

from __future__ import annotations

import json
from pathlib import Path

from scenes import (
    ACTORS,
    BUILDING,
    CAMERAS,
    CLIP_DURATION_S,
    EPOCH_ISO,
    RECOMMENDED_THRESHOLDS,
    SCENE_NAME,
    camera_yaw_pitch_deg,
    compute_projection_proof,
    fmt_clock,
    hfov_deg,
)

REALISM_LINE = (
    "人物须像真实安防监控录像中的真人，体态、步态和服装自然日常，避免卡通、摆拍和广告感，避免看向镜头。"
)

ANTI_HUMANOID_LINE = (
    "画面必须绝对无人（空场），严禁出现任何真人、假人模特、人形立牌、清晰人脸海报、人物雕像或人形玩偶。"
)

# Per-camera architectural & shop consistency instructions for realistic first-frame generation.
CAMERA_VISUAL_HINTS = {
    "m01": "南主入口落地玻璃双开大门（铝合金深灰框）、室内防滑地垫、浅米灰抛光地砖与暖白吊顶筒灯；门外街景轻微过曝自然。",
    "m02": (
        f"画面左侧为{BUILDING['shops_style']['1f_sw']}，外摆{BUILDING['promo_rack']['style']}；"
        "远景右侧中庭可见暖白吊顶与浅米灰抛光地砖，严格禁止任何服装假人模特或人物广告。"
    ),
    "m03": (
        f"中庭空地由两根浅灰石材方形立柱界定，画面右下方前景为{BUILDING['service_desk']['style']}一角（长方形单段柜台，禁止改成U形），"
        f"画面最右边缘仅露出一小角扶梯底端不锈钢梳齿板（不绘制完整上下行扶梯），左后与右后背景墙分别为西北生活馆与{BUILDING['shops_style']['1f_ne']}外墙，无人形立牌或模特。"
    ),
    "m04": (
        "严格保留第一张附件（M04 渲染图）自身的镜头透视与完整构图：画面中上方为一根浅灰石材方形立柱，右下方前景为不锈钢玻璃上行/下行自动扶梯入口及下段踏步，"
        f"右后背景为{BUILDING['shops_style']['1f_ne']}外墙与东侧通道口，左侧与中景为开阔浅米灰抛光地砖。"
        "第二张附件（新版 M03 写实首帧）仅作浅米灰地砖、灰白石材立柱与暖白灯光材质色温参考，严禁搬用 M03 视角、构图或服务台。"
    ),
    "m05": "1F 东通道两侧为浅米色石材墙面与商铺侧墙，尽头为深灰框玻璃双开门（通往地铁连廊），墙面无人物海报。",
    "m06": "1F 西直梯厅：两部拉丝不锈钢客梯门并列于米灰石材墙面，旁设简洁楼层指示牌与消火栓门，完全无人。",
    "m07": (
        "2F 东南扶梯到达口：左侧可见开放的 2F 扶梯楼板开口、透明玻璃安全护栏与不锈钢扶梯顶端梳齿板（扶手从下方自然升至 2F 地面，无地板穿模），"
        f"前方与右侧背景为{BUILDING['shops_style']['2f_south']}，绝无假人模特。"
    ),
    "m08": (
        f"2F 南回廊：左侧与背景为{BUILDING['shops_style']['2f_south']}，"
        "画面最右侧前景为一根完整落地的浅灰石材结构方形立柱：必须严格锁定附件渲染图的俯视三点透视斜向左棱与窄幅宽度，"
        "立柱左边界在上中段（人物通行高度区）须贴近右侧、位于画面水平宽度约 0.91–0.925 处（严禁向左加宽拉直越过 0.885，也不可退至 0.94 以右），"
        "立柱右侧实体必须无缝封堵至画面最右边框（严禁在立柱与右边框之间留出任何走廊缝隙），"
        "同时立柱左缘以左须清晰露出向柱后自然延伸的浅米灰回廊地面与远端店铺纵深通道。"
    ),
    "m09": (
        f"2F 西回廊岔口：正中后方为开放的 2F 西直梯厅入口及两部拉丝不锈钢客梯门，右侧墙面与通道连接{BUILDING['shops_style']['2f_nw']}（木质货架与母婴礼盒，无假人模特与玩偶），"
        "前景地面为平整开阔的浅米灰抛光地砖，严格按渲染图构图，底部不添加护栏。"
    ),
    "m10": (
        "2F 西北卫生间与母婴室前通道：浅米色墙板与柔和筒灯，右侧门洞上方挂简洁蓝底白色图标「卫生间 / 母婴室」标识牌，"
        "透过门洞可见正后方实心米白色错位隔墙（完全遮挡后方，不可见儿童区或另一条走廊）。"
    ),
    "m11": "2F 西直梯厅：与 1F M06 建筑样式一致的两部拉丝不锈钢客梯门、米灰石材墙面与「2F 西直梯厅」简洁指示牌，完全无人。",
    "m12": (
        f"2F 北东走廊与右侧{BUILDING['shops_style']['2f_ne_kids']}："
        "严格按附件渲染图仅保留画面右侧偏中的彩色斜向左门柱（约画面水平宽度 0.73–0.85）与画面上方（高度上缘约三分之一以内）挂有简洁标识「奇趣儿童区 KIDS ZONE」的彩色顶部门楣横梁（横梁向右自然延伸出右上画框）；"
        "严禁在画面右侧边缘或右下侧闭合补画任何右侧门柱或右门框，门楣以下从左门柱内侧直至画面最右边框必须完全敞开通透，"
        "直接露出一直延伸到画面最右边界的游乐区浅色软垫地面与远景低矮纯色几何软包积木及海洋球池；"
        "走廊左侧与橱窗仅作简约彩色几何装饰与纯色积木陈列，严禁任何毛绒玩偶、卡通人物或人形物。"
    ),
}


FRAME_REPAIR_CONSTRAINTS = {
    "m08": (
        "1344×756 静图修图门禁：当前首帧柱左界 x≈1176.4−0.120y 在通行高度带偏左 50–83px（85.1%–86.4%）致全相位遮挡判定失败；"
        "须还原渲染图俯视斜棱或将柱左界在 y∈[0,450]px 右移 +34~+112px（推荐甜点区 +70~+88px，中心 +78px，使 y=200px 处柱左界落在 1223–1241px / 91.0%–92.3%）；"
        "柱右侧 y∈[0,620]px 必须无缝封死至右边框 x=1344px(100%) 防人物重现，柱左缘以左 x∈[1140,1230]px 保留向柱后延伸的走廊通道纵深。"
    ),
    "m12": (
        "1344×756 静图修图门禁：当前首帧右下侧凭空补画了彩色右门柱，将通行带 y∈[368,566]px 框截断在 94.1%–95.1%（6/6 相位退化为遮挡触发）；"
        "须完整保留彩色左门柱（x∈[985,1145]px）与上方 y<=260px（v<=0.344）顶部门楣横梁，在 y∈[260,756]px 区域彻底移除右侧门柱/门框，"
        "确保门洞右缘畅通界 x_clear∈[1332,1344]px（99.11%–100.0%，推荐 1344px / 100% 完全无右柱，对齐 m12_render.png），使全 6 相位恢复 151.75s 3% 右缘直触并持续可见至 152.25s。"
    ),
}

STATIC_VS_VIDEO_BOUNDARY_MD = (
    "> **静图几何风险预审与实际生成视频边界说明**：\n"
    "> 1. **静图像素风险预审**（将 3D 规划轨迹叠加至 1344×756 写实首帧前景结构，如 `M08` 立柱左棱、`M12` 拱门右柱、`M01`/`M05` 玻璃门扇、`M10` 门洞右框）用于提前发现并消除首帧建筑结构偏移造成的**确定性 2D 视野截断风险**（校准依据见本地 `local/m08_m12_frame_calibration.md`）。\n"
    "> 2. **实际视频成片实测不可由静图替代**：静图结构合格不代表视频成片自动通过；视频生成模型仍可能产生穿闭合门、提前拐弯、步速漂移、母子重叠遮挡或服装背包形变。所有机位最终均须以 `.mp4` 实际成片经 `YOLOv8n + ByteTrack + OSNet`（`0.65` / `0.55` 双阈值）实测输出为准。"
)


def make_frame_prompt(cam: dict) -> str:
    hint = CAMERA_VISUAL_HINTS.get(cam["id"], "")
    return (
        f"将附件中的 Blender 3D 建筑渲染图转化为高度写实的中国现代室内购物中心（星悦广场）固定安防监控空场首帧。"
        f"机位：{cam['name']}（{cam['type']}，固定高位斜俯拍，16:9）。"
        f"严格锁定附件渲染图的建筑结构、墙体、立柱、扶梯开口/护栏、门框与镜头透视，不得增删建筑结构或改变相机视角。"
        f"统一材质与空间细节：微反光浅米灰抛光地砖、现代暖白吊顶筒灯与灯带、轻微监控广角镜头质感与轻度 H.264 压缩感，自然商业日光色温照明。"
        f"{hint}"
        f"{ANTI_HUMANOID_LINE}"
        f"画面右上角留出干净区域，不绘制任何监控文字、时间码或水印。"
    )


def _clean_crowd_text(crowd: str) -> str:
    for prefix in ("极低密度：", "中低密度：", "低密度：", "中密度："):
        if crowd.startswith(prefix):
            return crowd[len(prefix):]
    return crowd


def make_video_prompt(cam: dict) -> str:
    """Build pure visual surveillance video prompt with ZERO evaluation/benchmark jargon."""
    events = cam["events"]
    crowd_txt = _clean_crowd_text(cam["crowd"])
    if not events:
        ref_line = ""
        action = (
            f"{crowd_txt}"
            "普通成年路人自然静候或缓慢走过，其余时间画面保持平静空场。"
        )
    else:
        ev = events[0]
        actor = ACTORS[ev["identity"]]
        actor_desc = actor.get("prompt_description") or actor["description"]
        ref_line = "严格复用附件男童的同一衣着颜色、背包样式、鞋色与身高体型。"
        action = (
            f"人物衣着与体型：{actor_desc}"
            f"动作与时刻：{ev['prompt_action']}"
            f"背景行人：{crowd_txt}"
        )
    if cam["id"] == "m03":
        shared = "画面中的浅米灰地砖、右下角胡桃木长方形服务台与灰白石材立柱位置全片保持稳定不变。"
    elif cam["id"] == "m04":
        shared = "画面中的浅米灰地砖、不锈钢玻璃扶梯入口与灰白石材立柱位置全片保持稳定不变。"
    else:
        shared = ""
    return (
        f"室内购物中心（星悦广场），机位 {cam['name']}（{cam['type']}）。16:9，固定高位斜俯拍安防摄像头，"
        f"以附件写实空场首帧作为第 0 秒背景，严格锁定镜头、建筑结构、照明与透视，无运镜、无切镜、无缩放。"
        f"{ref_line}{action}{shared}"
        f"{REALISM_LINE}生成单段 10 秒录像，全程无声，不绘制时间戳、方框或任何监控文字。"
    )


def build_frame_prompts_json(base_dir: Path) -> list[dict]:
    local_dir = base_dir / "local"
    items = []
    for cam in CAMERAS:
        cid = cam["id"]
        files = [str(local_dir / "renders" / f"{cid}_render.png")]
        if cid == "m04":
            files.append(str(local_dir / "frames" / "m03_frame.png"))
        item = {
            "id": cid,
            "name": cam["name"],
            "files": files,
            "out": str(local_dir / "frames" / f"{cid}_frame.png"),
            "prompt": make_frame_prompt(cam),
        }
        if cid in FRAME_REPAIR_CONSTRAINTS:
            item["repair_constraint"] = FRAME_REPAIR_CONSTRAINTS[cid]
        items.append(item)
    return items


def _fmt_trigger_cell(p: dict) -> str:
    if p["role"] == "negative":
        return "无目标（负例）"
    vis = p.get("visible_common_s")
    clip_vis = p.get("visible_clip_s")
    vis_txt = f"4fps可见 `{vis[0]:.2f}–{vis[1]:.2f}s`（片内 `{clip_vis[0]:.2f}–{clip_vis[1]:.2f}s`）" if vis else ""
    fe = p.get("first_edge_contact_3pct")
    first_txt = ""
    if fe:
        if fe.get("filtered_as_entry"):
            first_txt = f"；首次碰3%边 `{fe['common_s']:.2f}s`（{fe['sides']}，入画触边被3.1 `previous is False` 过滤）"
        else:
            first_txt = f"；首次碰3%边即出口 `{fe['common_s']:.2f}s`（{fe['sides']}）"
    if p["trigger_mode"] == "edge_3pct":
        de = p["direct_3pct_edge"]
        return (
            f"{vis_txt}{first_txt}；**3.1实际出口触发** `{de['common_s']:.2f}s`（片内 `{de['clip_s']:.2f}s`，{de['sides']}，框 `{de['bbox_norm']}`），"
            f"4fps末帧 `{vis[1]:.2f}s`"
        )
    if p["trigger_mode"] == "occluded_exit":
        return (
            f"{vis_txt}{first_txt}；**3.1实际出口触发** 近边柱遮挡 `occluded_exit`（不直接触3%边、不重现，末帧 `{p['trigger_common_s']:.2f}s`，"
            f"距右缘 `{p['occluded_last_edge_dist']:.3f}` <= 0.12，框 `{p['last_bbox_norm']}`）"
        )
    return "未触发"


def build_frame_descriptions_md(proof: dict) -> str:
    lines = [
        f"# {SCENE_NAME} · 各摄像头画面说明与投影核验",
        "",
        f"共同时间起点：`{EPOCH_ISO}`（每路录像计划约 `{int(CLIP_DURATION_S)}` 秒；左右均指监控观察者视角）。",
        "每台摄像头先以 Blender 3D 模型（`36m × 28m`，1F 地面 `0.0m` / 2F 地面 `4.8m`，含 2F 扶梯开口孔、2F 盲区中置错位隔墙、M08 近边立柱与统一服务台/店铺）渲染空场视角图（`local/renders/mXX_render.png`），并通过 4fps 精确 3D→2D 投影核验（`local/projection_proof.json`），再转为写实空场首帧（`local/frames/mXX_frame.png`）。",
        "",
        STATIC_VS_VIDEO_BOUNDARY_MD,
        "",
    ]
    for cam in CAMERAS:
        cid = cam["id"]
        yaw, pitch = camera_yaw_pitch_deg(cam)
        fov = hfov_deg(cam["lens_mm"])
        nb = "、".join(n.upper() for n in cam["neighbors"]) if cam["neighbors"] else "无（终点/外部盲区）"
        p = proof["cameras"][cid]
        lines.extend(
            [
                f"## {cid.upper()} · {cam['name']}（{cam['floor']}）",
                "",
                f"- **安装参数**：坐标 `{cam['pos']}`，朝向 `{cam['look_at']}`（方位 `{yaw}°`，俯角 `{pitch}°`），{cam['type']}（等效 `{cam['lens_mm']}mm`，HFOV `{fov}°`）",
                f"- **录像时段**：共同时间 `{fmt_clock(cam['start_s'])} – {fmt_clock(cam['start_s'] + CLIP_DURATION_S)}` | **出向邻接**：{nb}",
                f"- **视野覆盖与盲区**：{cam['coverage']}",
                f"- **人群密度**：{cam['crowd']}",
                f"- **验证能力**：{'、'.join(cam['capabilities'])}",
                f"- **3D→2D 投影结论**：片内 0s 空场 `{p['empty_at_0s']}` ｜ 触发机制：{_fmt_trigger_cell(p)}",
                f"- **本地资产**：Blender 渲染图 `local/renders/{cid}_render.png` ｜ 写实首帧 `local/frames/{cid}_frame.png`",
            ]
            + ([f"- **首帧静图修图约束**：{FRAME_REPAIR_CONSTRAINTS[cid]}"] if cid in FRAME_REPAIR_CONSTRAINTS else [])
            + [
                "",
                "**剧情画面说明（各时刻出现人物与进出方向）**：",
            ]
        )
        if not cam["events"]:
            lines.append(f"- 本路为**负例机位**（无目标男童与干扰男童）。仅出现背景普通路人：{cam['crowd']}")
        else:
            for ev in cam["events"]:
                vis = p["visible_common_s"]
                cvis = p["visible_clip_s"]
                who = ACTORS[ev["identity"]]["role"]
                if ev["companions"]:
                    who += " + " + "、".join(ACTORS[c]["role"] for c in ev["companions"])
                lines.append(
                    f"- **4fps 实测共同时间 `{fmt_clock(vis[0])}–{fmt_clock(vis[1])}`（`{vis[0]:.2f}–{vis[1]:.2f}s`，片内 `{cvis[0]:.2f}–{cvis[1]:.2f}s`）**："
                    f"出现 **{who}**，方向：**{ev['entry']}入{ev['exit']}出**。{ev['note']}"
                )
        lines.append("")
    return "\n".join(lines)


def build_video_prompts_md() -> str:
    lines = [
        f"# {SCENE_NAME} · 首帧与视频生成提示词（本地修订版：含 M08/M12 修图门禁与动作细化）",
        "",
        "> **当前阶段说明**：本阶段已完成 36m×28m 两层商场几何重构、3D→2D 投影证明、12 路写实空场首帧初版复验与 M08/M12 首帧修图范围校准（M03 提示词保持不变）。",
        "",
        STATIC_VS_VIDEO_BOUNDARY_MD,
        "",
        "## 一、人物参考图提示词（共 2 张：走失男童与干扰男童）",
        "",
        "全部人物均为虚构角色，不使用真实人物照片。视频生成前仅准备 **2 张**男童全身参考图（正面+背面并列，纯浅灰背景）。同行母亲仅出现在 M01/M02，**仅通过提示词文字固定衣着与配饰**，不制作、不上传母亲附件图（是否补做母亲参考图仅作后续优化项记录）。",
        "",
    ]

    required_actors = [(k, a) for k, a in ACTORS.items() if a.get("reference_required")]

    for idx, (_, actor) in enumerate(required_actors, 1):
        lines.extend(
            [
                f"### 1.{idx} {actor['role']}（`{actor['code']}`）→ `local/references/{actor['reference_file']}`",
                "",
                f"提示词：「生成虚构人物全身参考图，正面与背面并列，纯浅灰背景，服装颜色、背包和鞋前后完全一致。{actor.get('prompt_description') or actor['description']}{REALISM_LINE}」",
                "",
            ]
        )

    guardian = ACTORS["guardian"]
    lines.extend(
        [
            "### 1.3 同行家属（母亲）文字衣着设定（无参考图附件）",
            "",
            f"- **文字固定衣着**：{guardian['description']}",
            "- **后续优化说明**：当前流程仅用文字固定母亲衣着，不生成也不上传母亲图片附件；仅在后续需要进一步强化 M01/M02 跨段人物一致性时再考虑作为优化项补充。",
            "",
        ]
    )

    lines.extend(
        [
            "## 二、各路写实空场首帧提示词（基于 Blender 渲染图，统一服务台/店铺并严禁人形物）",
            "",
            "验收门禁：12 张写实空场首帧须通过 `YOLOv8n conf>=0.15` 人体检测，**12 张人检出数全部为 0**。",
            "",
        ]
    )
    for idx, cam in enumerate(CAMERAS, 1):
        cid = cam["id"]
        att = f"`local/renders/{cid}_render.png`"
        if cid == "m04":
            att += "、`local/frames/m03_frame.png`（仅参考材质与灯光色温，严格保留 M04 渲染图构图）"
        lines.extend(
            [
                f"### 2.{idx} {cid.upper()} · {cam['name']} → `local/frames/{cid}_frame.png`",
                "",
                f"- **上传附件**：{att}",
                f"- **提示词**：「{make_frame_prompt(cam)}」",
            ]
            + ([f"- **修图/重生成几何门禁**：{FRAME_REPAIR_CONSTRAINTS[cid]}"] if cid in FRAME_REPAIR_CONSTRAINTS else [])
            + [""]
        )

    lines.extend(
        [
            "## 三、各路视频生成提示词（纯画面动作描述，不含评测术语；审阅通过后再执行）",
            "",
            "执行建议：在 Gemini Ultra（默认多模态档 `4 Neon`）逐段新建聊天 → `Upload & tools → Create video`（16:9, 10s），上传对应写实首帧与所需男童参考图（母亲仅由文字固定衣着，无母亲图片附件）；成片按 0.5–1s 抽帧验片，不合格保留原件并附重试句最多重试 2 次。",
            "",
        ]
    )
    for idx, cam in enumerate(CAMERAS, 1):
        cid = cam["id"]
        atts = [f"`local/frames/{cid}_frame.png`"]
        if cam["events"]:
            ev = cam["events"][0]
            actor = ACTORS[ev["identity"]]
            if actor.get("reference_required"):
                atts.append(f"`local/references/{actor['reference_file']}`")
        custom_checks = {
            "m01": "左侧双层玻璃门须先行开启、母子约片内 2 秒经中央敞开门扇入室（严禁穿闭合玻璃门），约 6.75 秒触右缘、7.3–7.5 秒完全右出。",
            "m02": "母子入画与走向促销台时左右横向错开半步互不遮挡（男童黄衣红包全程外露），男童于片内第 7 秒前彻底离开画面右侧，片内 7–10 秒母亲原地独自留场满完整 3 秒。",
            "m05": "左侧深灰框玻璃双开拉门须先拉开开启，男童约片内 6.75 秒穿过敞开门框继续左行，7.75 秒触最左边缘、约 8.55 秒全出并留约 1.45 秒尾空场（严禁穿闭合门或门前停步）。",
            "m07": "男童绕过扶梯顶端护柱向右前行，片内 7.75 秒触右边缘、片内 8.0 秒右缘仍有清晰身影、约 8.25–8.3 秒全出（切勿在 7 秒提前全出）。",
            "m08": "基于校准后立柱首帧（y=200px 柱左界 91%–92.3%、柱右封边至 100%），男童于片内约 8.5–8.8 秒走入右侧立柱背后完全遮挡消失，未直接触及右边界且至 10 秒不再重现。",
            "m09": "电梯厅位于画面正后方，男童在近景开阔地面由左向右横向直行穿过岔口（不向正后方电梯厅拐入），6.75 秒触右缘、约 7.3 秒全出。",
            "m10": "男童沿前侧走廊向右直行至片内 7.0 秒先清晰触及画面最右边缘，再顺势转入右侧门洞出画（严禁触右缘前提前拐入深处隐没）。",
            "m12": "基于去右柱敞开拱门首帧（右缘畅通界 >=99.1% 直至 100%），男童穿过左门柱右侧敞开门洞，片内 7.75 秒触最右边缘、约 8.25 秒全出。",
        }
        custom_retries = {
            "m01": "从原附件重新生成，严格锁定首帧建筑结构，确保左侧双层中央玻璃门先推拉开启、母子约第 2 秒穿过敞开门框（绝不穿闭合玻璃门），向右自然步行至 6.75 秒触右缘后走出画面。",
            "m02": "从原附件重新生成，严格锁定首帧促销台与建筑结构，母子同行保持左右横向错位互不遮挡，第 3 秒母亲停在左侧促销台原地不动，第 4 秒男童跑向右侧并在第 7 秒前彻底出画，7–10 秒仅母亲一人原地留场。",
            "m05": "从原附件重新生成，严格锁定首帧走廊与左侧玻璃拉门，确保玻璃门先拉开开启、男童约 6.75 秒过门后继续向左走到画面最左边缘（7.75 秒触左缘、约 8.55 秒彻底左出并留 1.45 秒空场）。",
            "m07": "从原附件重新生成，严格锁定首帧 2F 扶梯口与背景店铺，放缓步速使男童在片内 7.75 秒触及画面右边缘、片内 8.0 秒右边缘仍有身影、约 8.3 秒才完全走出（禁止在 7 秒提前出画）。",
            "m08": "从校准后首帧附件重新生成，严格锁定监控视角与右侧石材立柱位置，按原提示词让男童平稳向右走入立柱背后被遮挡消失，之后直至 10 秒结束不再出现。",
            "m09": "从原附件重新生成，严格锁定正后方电梯厅与前景地砖，让男童仅在画面前景由左向右横向直行穿过并触及右边缘出画，不转向正后方电梯厅。",
            "m10": "从原附件重新生成，严格锁定走廊与右侧门洞，让男童沿前景一直向右走到片内 7.0 秒先触及画面最右边框后再转入门洞离开，禁止提前拐弯消失。",
            "m12": "从去右柱敞开首帧附件重新生成，严格锁定左门柱与顶部门楣，让男童从敞开的右侧门洞一直走到画面最右边缘（7.75 秒触右缘、约 8.25 秒走出画面）。",
        }
        exit_check = custom_checks.get(
            cid,
            "全程无儿童进入，背景保持稳定空场。"
            if not cam["events"]
            else "入出画方向与离开秒数符合提示词，出画时清晰越过画面边缘。",
        )
        retry_line = custom_retries.get(
            cid,
            "从原附件重新生成，严格锁定首帧监控视角与建筑结构，仅保留自然静候的普通成年路人，全程不出现儿童。"
            if not cam["events"]
            else "从原附件重新生成，严格锁定首帧监控视角与建筑结构，按原提示词落实人物衣着背包特征、入出画方向与离开秒数，确保出画前清晰触及画面边缘。",
        )
        lines.extend(
            [
                f"### 3.{idx} {cid.upper()} · {cam['name']} → `local/videos/{cid}_video.mp4`",
                "",
                f"- **录像时段**：共同时间 `{fmt_clock(cam['start_s'])} – {fmt_clock(cam['start_s'] + CLIP_DURATION_S)}`",
                f"- **上传附件**：{'、'.join(atts)}",
                f"- **提示词**：「{make_video_prompt(cam)}」",
                f"- **验片要点**：镜头与首帧背景完全锁定无漂移；人物衣着背包鞋色一致；{exit_check}无切镜、无文字水印。",
                f"- **重试补充句**：「{retry_line}」",
                "",
            ]
        )
    return "\n".join(lines)


def build_review_overview_md(base_dir: Path, proof: dict) -> str:
    frames_dir = base_dir / "local" / "frames"
    renders_dir = base_dir / "local" / "renders"
    m12_end = float(CAMERAS[-1]["start_s"] + CLIP_DURATION_S)
    covis = proof["m03_m04_raw_covisibility"]
    par = proof["m04_m05_retrieval_parallel"]
    gaps = proof["story_vs_sampled_gaps"]
    esc_gap = gaps["escalator_1f_to_2f"]
    bz_gap = gaps["blind_zone_2f_m10_to_m12"]

    m02_exit = proof["m02_child_24fps_full_exit"]
    m03_exit = proof["m03_child_24fps_exit_tiers"]
    m05_exit = proof["m05_decoy_24fps_full_exit"]
    m03_p = proof["cameras"]["m03"]
    m05_p = proof["cameras"]["m05"]
    m12_p = proof["cameras"]["m12"]
    grp_b = "、".join(c.upper() for c in par["timeline_group_before_excl_m05"])
    grp_a = "、".join(c.upper() for c in par["timeline_group_after_excl_m05"])
    yolo_audit_path = base_dir / "local" / "frames_yolo_audit.json"
    yolo_audit = json.loads(yolo_audit_path.read_text(encoding="utf-8")) if yolo_audit_path.exists() else None
    all_v2_frames_ready = all(
        (frames_dir / f"{c['id']}_frame.png").exists()
        and (renders_dir / f"{c['id']}_render.png").exists()
        and (frames_dir / f"{c['id']}_frame.png").stat().st_mtime >= (renders_dir / f"{c['id']}_render.png").stat().st_mtime
        for c in CAMERAS
    )
    stage_badge = "阶段2写实首帧已更新版" if all_v2_frames_ready else "几何与文档复核版"

    lines = [
        f"# {SCENE_NAME} · 用户审阅一页总览（{stage_badge}）",
        "",
        "本页汇总重构后的 **36m×28m 两层商场平面总图、3D→2D 投影与实体全高碰撞核验、12 路机位画面预览、统一剧情（精确保留小数秒，区分触边/有效框/彻底出画）与 3.1 双阈值/完整时间窗验收口径**。旧版资产完整保留在 `local/backup_v1/`。",
        "",
        STATIC_VS_VIDEO_BOUNDARY_MD,
        "",
        "## 1. 场景一图看懂（双层俯视平面总图）",
        "",
        "![星悦广场双层俯视平面总图](local/floorplan_overview.png)",
        "",
        f"- **剧情主线与三层离画口径（触边 / 有效框 / 彻底出画）**：母亲 `G` 与 7 岁男童 `T`（亮黄外套、深蓝裤、**红色双肩包**、白鞋）以 `1.20–1.44 m/s` 于 `0.25s` 从 `M01` 入场；`10.00s` 母亲在 `M02` 西南服装店外摆促销台停步看衣；`11.00s` `T` 分离独自跑向东侧，**`M02` 片内 `6.50s`（共同 `13.50s`）右缘触边、有效框末帧 `4fps 6.75s` / `24fps 6.833s`、`6.958s` 余 1 点、`7.000s` 起彻底出画，母亲严格单留 `{m02_exit['mother_alone_duration_s']:.2f}s`（`{m02_exit['mother_alone_frames_24fps']}/24` 帧）**；经 `M03`（无服务台中段割裂，4fps 有效框 `{m03_p['visible_common_s'][0]:.2f}–{m03_p['visible_common_s'][1]:.2f}s`，片内 `7.00s` 触右 3% 边、`7.50s` 仍有有效框、`24fps` 有效框至 `{m03_exit['valid_bbox_24fps_clip_s'][1]:.3f}s`、`{m03_exit['first_full_empty_clip_s']:.3f}s` 起彻底出画）与 `M04`（原片 4fps 共视 `{covis['common_s'][0]:.2f}–{covis['common_s'][1]:.2f}s`，零干扰童串镜）踏上 1F→2F 上行扶梯（**剧情扶梯全程 `14.0s` 含中段盲区 `12.0s`；4fps 采样间隔 `M04` 末帧 `{esc_gap['m04_4fps_last_visible_s']:.2f}s` → `M07` 首帧 `{esc_gap['m07_4fps_first_visible_s']:.2f}s` 为 `{esc_gap['sampled_interclip_gap_s']:.2f}s`，触边 `{esc_gap['m04_exit_trigger_s']:.2f}s` → `M07` 首帧为 `{esc_gap['sampled_trigger_to_next_start_s']:.2f}s`**）；抵达 2F `M07` → `M08`（**末端近右缘被结构柱遮挡消失，末帧 `50.75s` 距右缘 `7.4%`，不直接触 3% 边、不重现**，触发 `occluded_exit`）→ `M09` → `M10`（经错位隔墙绕行盲区：**剧情盲区 `75.0s`，4fps 采样间隔 `M10` 末帧 `{bz_gap['m10_4fps_last_visible_s']:.2f}s` → `M12` 首帧 `{bz_gap['m12_4fps_first_visible_s']:.2f}s` 为 `{bz_gap['sampled_interclip_gap_s']:.2f}s`，触边 `{bz_gap['m10_exit_trigger_s']:.2f}s` → `M12` 首帧为 `{bz_gap['sampled_trigger_to_next_start_s']:.2f}s`**）→ `M12`（`{m12_p['visible_common_s'][0]:.2f}–{m12_p['visible_common_s'][1]:.2f}s`，`{m12_p['trigger_common_s']:.2f}s` 触右 3% 边进入无监控儿童游乐区，**触边无邻居，最后出现锁定 `M12@{m12_p['visible_common_s'][1]:.2f}s`**）。",
        f"- **原片共视、检索并行、M05 右入左出与真实分组口径**：`M03`/`M04` 原片 4fps 共视 `{covis['common_s'][0]:.2f}–{covis['common_s'][1]:.2f}s`；3.1 检索从 `M03` 出口触发（`{par['m03_trigger_s']:.2f}s`）起同时排队查 `M04` 与 `M05`（干扰男童 `D` 沿 1F 东通道 `Y=-1.2` 行进，与 `M04` 视野完全隔离、`decoy_leak=[]`；`M05` 为**右入左出**，4fps 有效框 `{m05_p['visible_common_s'][0]:.2f}–{m05_p['visible_common_s'][1]:.2f}s`，`{m05_p['trigger_common_s']:.2f}s` 左缘触边触发，24fps 有效框末帧 `{m05_exit['valid_bbox_common_s'][1]:.3f}s`，`{m05_exit['any_sample_common_s'][1]:.3f}s` 余 1 点，`{m05_exit['first_full_empty_common_s']:.3f}s` 起彻底出画，**全空尾 `{m05_exit['tail_full_empty_frames_24fps']}/24 ≈ {m05_exit['tail_empty_duration_s']:.3f}s`**）。因 `M03` 触边后至 4fps 末帧（`{par['m03_full_exit_s']:.2f}s`）存在 `{par['m03_m04_tail_overlap_s']:.2f}s` 边缘尾帧，而 `M04` 起检即命中（`{par['m04_retrieved_window_s'][0]:.2f}–{par['m04_retrieved_window_s'][1]:.2f}s`）且与 `M05` 严格重叠 `{par['strict_overlap_s']:.2f}s`，按 3.1 `timeline()` 的 `start < prev_end` 条件，**实测检索分组为 `[{grp_b}]`，排除 `M05` 后为 `[{grp_a}]`**（仅当 `M03` 触边即末帧 `m03.end == m03.edge` 时 `M03` 与 `M04` 拆为先后两组）；`M06`/`M11` 为西直梯厅负例。",
        "",
        "## 2. 12 路机位预览与 3D→2D 投影触发核验（区分首次碰边、有效框与彻底出画）",
        "",
        "> **3.1 出口过滤规则（`3.1/vision.py:81-84`）**：`near and previous is False and clip['edge'] is None`。入画首帧（`previous is None`）或连续贴入画边（`previous is True`）均被过滤；仅在进入画面内部（`previous=False`）后再触及 3% 边界时才触发出口。",
        "",
        "| 机位 | 当前预览图（新版写实首帧 / 冻结几何渲染图） | 4fps 精确时刻、首次碰边与 3.1 实际出口触发证据 |",
        "| --- | --- | --- |",
    ]

    for cam in CAMERAS:
        cid = cam["id"]
        frame_p = frames_dir / f"{cid}_frame.png"
        render_p = renders_dir / f"{cid}_render.png"
        # Only display frame if it is newer than the current geometry render (Stage 2 completed).
        use_frame = frame_p.exists() and render_p.exists() and frame_p.stat().st_mtime >= render_p.stat().st_mtime
        img_rel = f"local/frames/{cid}_frame.png" if use_frame else f"local/renders/{cid}_render.png"
        yolo_note = ""
        if use_frame and yolo_audit and cid in yolo_audit.get("frames", {}):
            ya = yolo_audit["frames"][cid]
            yolo_note = f"（YOLOv8n>=0.15 person={ya['person_count']}）"
        img_tag = f"新版写实首帧{yolo_note}" if use_frame else "冻结几何渲染（待生成新版首帧）"
        p = proof["cameras"][cid]
        caps = "、".join(cam["capabilities"])
        if cam["events"]:
            vis = p["visible_common_s"]
            cvis = p["visible_clip_s"]
            ev = cam["events"][0]
            timing = f"`{fmt_clock(vis[0])}–{fmt_clock(vis[1])}` (`{vis[0]:.2f}–{vis[1]:.2f}s`, 片内 `{cvis[0]:.2f}–{cvis[1]:.2f}s`, {ev['entry']}入{ev['exit']}出)"
        else:
            timing = "无目标（仅普通成年路人）"
        lines.append(
            f"| **{cid.upper()}**<br>{cam['name']}<br>`{fmt_clock(cam['start_s'])}` 起 | "
            f"![{cid.upper()}]({img_rel})<br><sub>{img_tag}</sub> | "
            f"**{timing}**<br>{_fmt_trigger_cell(p)}<br>{caps} |"
        )

    lines.extend(
        [
            "",
            "## 3. 3.1 验收口径：双阈值与完整时间窗",
            "",
            f"- **双阈值对照**：界面默认阈值 **`{RECOMMENDED_THRESHOLDS['ui_default']}`** 与跨视角基准对照阈值 **`{RECOMMENDED_THRESHOLDS['benchmark_cross_view']}`** 分别执行验收并记录差异（验证跨视角召回与 `M05` 相似衣着干扰入列/人工排除）。",
            f"- **完整时间窗**：报警起查（`M02` 起点）使用 **`10:00:07 – {fmt_clock(m12_end + 1)}`（`[7.0, {m12_end + 1:.1f}]s`）**；全剧情起查（`M01` 起点）使用 **`10:00:00 – {fmt_clock(m12_end + 1)}`（`[0.0, {m12_end + 1:.1f}]s`）**，确保完整覆盖 `M12` 录像末尾（`{fmt_clock(m12_end)}`）与盲区重现段。",
            "",
            "## 4. 关键几何修复与人物参考策略",
            "",
            "1. **建筑结构、穿井灯带截断与全身零碰撞**：2F 楼板在 `X∈[6.6,9.8], Y∈[-10.0,-1.0]` 完整开出 **2F 扶梯孔**并加装三面玻璃安全护栏；1F 吊顶灯带截断于 `X=6.2`（扶梯孔西侧）与 `X=-6.4`（中庭西侧），绝不横穿扶梯井或中庭挑空；2F 盲区内置 **`X=0, Y∈[10.0,14.0]` 错位不透明隔墙**，射线核验 `M10 ↔ M12` 门洞直视 100% 阻断；全线补齐扶梯护柱与隔墙绕行，Blender 24fps 全身 16 射线圆柱（男童 `R=0.18m, H=1.22m` / 母亲 `R=0.22m, H=1.64m`）与侧向 BVH 检测全场景实体（含灯带、吊顶、楼板）全部 **0 碰撞**。",
            f"2. **侧拍取景、零串镜与三层离画口径**：全部 12 路侧拍（`36m×28m` 商场，全角色步速 `<= 1.44 m/s`），重开落盘 `local/mall_scene.blend` 核验 12 相机与 `scenes.py` 误差 `0.000001`；`M02` 男童 `6.50s` 右缘触边、有效框至 `6.833s`、`6.958s` 余 1 点、`7.000s` 起彻底出画，母亲严格单留 `{m02_exit['mother_alone_duration_s']:.2f}s`（`72/24` 帧）；`M03` 单段无割裂（片内 `7.00s` 触边、`7.50s` 仍有框、`7.833s` 起彻底出画）；`M04` 与 `M05` 视野隔离零串镜；`M05` 右入左出、`28.500s` 余 1 点、`28.542s` 起彻底全空（全空尾 `{m05_exit['tail_full_empty_frames_24fps']}/24 ≈ {m05_exit['tail_empty_duration_s']:.3f}s`）；`M08` 末端近右缘被石材柱遮挡且不触 3% 边、不重现，触发 `occluded_exit`。",
            "3. **统一服务台/店铺、零人形物与 M08/M12 静图几何修图门禁**：服务台统一为单段胡桃木长方形柜台（M03 仅右下角见服务台、最右仅见扶梯梳齿板一角），2F 南侧统一为亲子餐饮与母婴生活馆，M09 底部无护栏；全部 12 张写实空场首帧须通过 **`YOLOv8n conf>=0.15` 人检出为 0** 门禁（检测证据见 `local/frames_yolo_audit.json`）。针对首帧静图像素复验发现的两处前景结构偏移，已建立全 6 相位校准门禁（`local/m08_m12_frame_calibration.md`）：`M08` 立柱左界在 `1344×756` 下须右移 `+34 ~ +112 px`（推荐 `+70 ~ +88 px`，使 `y=200px` 柱左界位于 `91.0%–92.3%`、柱右封边至 `100%` 并保留柱后走廊纵深）；`M12` 保留左门柱与 `y<=260px` 顶部门楣、彻底移除右门柱使右缘畅通界 `x_clear ∈ [1332, 1344] px`（`99.1%–100%`）。",
            "4. **人物参考、动作防穿门与提示词净化**：仅保留 7 岁走失男童与干扰男童 **2 张参考图**，母亲仅用文字固定衣着，无母亲图片路径字段与附件要求；视频动作提示词明确 `M01`/`M05` 玻璃门先开启再通过、`M02` 母子横向错位防互遮且母亲原地留场满 3 秒、`M07` 片内 `7.75s` 触右缘 `8.0s` 仍有框、`M09` 正后方电梯厅前景横穿、`M10` 先触最右缘再转入门洞（`M03` 提示词保持不变），且全部提示词 0 评测术语。",
            "",
            "## 5. 相关文档索引",
            "",
            "- 场景设计详版：[场景设计.md](场景设计.md)",
            "- 机器可读配置与 GT：[scenes.py](scenes.py) / [gt-planned.json](gt-planned.json) / [cameras-planned.json](cameras-planned.json)",
            "- 12 路画面说明：[画面说明.md](画面说明.md)",
            "- 首帧与视频提示词：[视频提示词.md](视频提示词.md)",
            "- Blender 建模与投影核验脚本：[build_mall_blender.py](build_mall_blender.py)（本地资产含 `local/mall_scene.blend`、`local/projection_proof.json` 与 `local/backup_v1/` 旧素材备份）",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    proof = compute_projection_proof()
    (base_dir / "画面说明.md").write_text(build_frame_descriptions_md(proof), encoding="utf-8")
    (base_dir / "视频提示词.md").write_text(build_video_prompts_md(), encoding="utf-8")
    (base_dir / "审阅总览.md").write_text(build_review_overview_md(base_dir, proof), encoding="utf-8")
    local_dir = base_dir / "local"
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "frame_prompts.json").write_text(
        json.dumps(build_frame_prompts_json(base_dir), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Generated 画面说明.md, 视频提示词.md, 审阅总览.md, and local/frame_prompts.json")


if __name__ == "__main__":
    main()
