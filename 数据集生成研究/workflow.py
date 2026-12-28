"""Prepare a local Chrome generation queue and assemble a Tracking 3.1 workspace."""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from scenes import SCENES, load

REALISM = "人物须像真实安防录像中的真人，体态和服装自然，避免卡通、摆拍和广告感。"
SHARED_FEATURES = "地面纹理、扶梯、围栏和店铺布局"

ROOT = Path(__file__).resolve().parent / "local" / "runs"
EPOCH = datetime(2026, 1, 1, 0, tzinfo=timezone.utc).timestamp()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def video_role(scene, reference, neighbors):
    if reference is None:
        return "空场无人"
    if reference == "decoy":
        return "干扰者"
    if scene == "terminal" and not neighbors:
        return "目标终点"
    return "目标"


def video_filename(scene, camera, name, reference, neighbors):
    safe_name = name.replace("/", "-").replace("\\", "-").strip()
    return f"{camera}_{safe_name}_{video_role(scene, reference, neighbors)}.mp4"


def design(scene):
    location, target, distractor, cameras, views, frame_sources = load(scene)
    entries = {}
    events = []
    for camera, name, start, identity, interval, neighbors in cameras:
        decoy = identity == "D"
        actor = distractor if decoy else target if interval else "空场"
        motion = "全程无人"
        if interval:
            begin, end, entry, exit_side = interval
            motion = f"片内 {begin} 秒从画面{entry}侧入画，{end} 秒从{exit_side}侧触边出画，前后保持空场。人物为{actor}。"
            events.append(dict(camera=camera, identity="decoy" if decoy else "target",
                               start_s=start + begin, end_s=start + end,
                               entry=entry, exit=exit_side))
        style = (f"{location}，机位{name}，{views[camera]}。16:9，固定高位斜俯拍安防摄像头，"
                 "保留完整通行区域和画面左右边界，普通照明，轻压缩，无运镜、无切镜、无真实标识。")
        frame_source = frame_sources.get(camera)
        frame_prompt = "生成无人首帧，右上角留空给后期时钟。"
        if frame_source:
            frame_prompt += (f"上传的是 {frame_source.upper()} 机位的首帧。以它为同一地点的参考，"
                             f"保持同一平台的{SHARED_FEATURES}，按本机位朝向重新构图，"
                             "让遮挡和透视随视角自然改变，禁止镜像翻转或重新布置场地。")
        reference = "decoy" if decoy else "target" if interval else None
        entries[camera] = dict(name=name, start_s=start, neighbors=neighbors,
                               frame_source=frame_source,
                               video_file=video_filename(scene, camera, name, reference, neighbors),
                               prompts={
            "reference": f"生成虚构成年人物全身参考图，正面与背面并列，衣服颜色和包保持一致。{actor}。" + REALISM,
            "frame": style + frame_prompt,
            "video": style + "以附件空场作为首帧。有人物参考时复用同一服装、体型、鞋和包。"
            + motion + (REALISM + "以自然步态行走，避免看向镜头。" if interval else "") + "生成单段 10 秒录像，锁定背景、曝光和透视，全程无声，不绘制时钟。",
        }, reference=reference)
    targets = [event for event in events if event["identity"] == "target"]
    return dict(scene=scene, location=location, epoch=EPOCH, cameras=entries,
                seed="a", expected_branches=[["b", "c"]] if scene == "fork" else [],
                expected_last=max(targets, key=lambda event: event["end_s"]),
                events=events, status="planned")


def prompt_document(plan):
    scene = plan["scene"]
    folder = f"local/downloads/{scene}"
    lines = [
        f"# {scene} 手工生成提示词",
        f"先看[场景设计](../场景/{scene}.md)。按下列顺序操作。"
        f"在研究目录下建立 `{folder}/`，保存下载原件。"
        "图片若实际为 JPEG 或 WebP，保留真实扩展名，后续上传实际文件。",
        "在 https://chatgpt.com/ 生成图片，在 https://gemini.google.com/ 生成视频。"
        "遇到登录、验证码、付费、升级或额度提示时停止。"
        "记录每份合格素材的实际路径、服务和完成时间（ISO 8601，含时区）。",
    ]
    steps = []
    references = {"target": "reference.png", "decoy": "decoy.png"}
    added = set()
    for entry in plan["cameras"].values():
        actor = entry["reference"]
        if actor and actor not in added:
            steps.append(("ChatGPT", references[actor], [], entry["prompts"]["reference"],
                          "前后服装、包和鞋一致，人物为虚构成人。",
                          "重做人物参考图。正背两视图必须是同一名虚构成年人，严格保留指定衣裤、背包和鞋。"))
            added.add(actor)
    for camera, entry in plan["cameras"].items():
        source = entry["frame_source"]
        attachments = [f"{source}-frame.png"] if source else []
        check = "画面无人，机位方向、通道和左右边界清楚。"
        retry = "重做无人首帧。按指定机位方向保留完整通行区与出入边界，清除人物和文字。"
        if source:
            check += f"对照 {source.upper()} 路核对{SHARED_FEATURES}及固定物的相对位置，确认视差和遮挡符合相对视角。"
            retry += f"重新上传 {source.upper()} 路原参考图，锁定{SHARED_FEATURES}，仅改变观察位置与朝向。"
        steps.append(("ChatGPT", f"{camera}-frame.png", attachments,
                      entry["prompts"]["frame"], check, retry))
    for camera, entry in plan["cameras"].items():
        attachments = [f"{camera}-frame.png"]
        if entry["reference"]:
            attachments.append(references[entry["reference"]])
        check = "全片背景稳定，无切镜；按剧本核对空场或人物身份、入出画方向和触边时刻。有人时核对真人观感与自然步态。"
        if entry["frame_source"]:
            check += f"对照共视机位，确认{SHARED_FEATURES}在同一平台上且全片稳定。"
        steps.append(("Gemini", entry["video_file"], attachments, entry["prompts"]["video"], check,
                      "从原附件重新生成。锁定首帧背景和镜头。逐一落实原提示词中的人数、"
                      "衣着、入出画方向和秒数，保留触边时仍能看到人物的画面。"))
    for number, (service, output, inputs, prompt, check, retry) in enumerate(steps, 1):
        attachments = "、".join(f"`{folder}/{path}`" for path in inputs) or "无"
        lines.append(
            f"## {number}. {service} · {output}\n\n"
            f"上传附件 {attachments}。下载到 `{folder}/{output}`。\n\n"
            f"提示词「{prompt}」\n\n"
            f"检查。{check}\n\n"
            f"不合格时保留原件，重发该步原提示词并附加「{retry}」"
        )
    return "\n\n".join(lines) + "\n"


def chrome_instructions(scene):
    folder = ROOT.parent / "downloads" / scene
    folder.mkdir(parents=True, exist_ok=True)
    guide = (ROOT.parent.parent / "提示词" / f"{scene}.md").read_text(encoding="utf-8")
    guide = guide.replace(f"local/downloads/{scene}", str(folder))
    guide = guide.replace(f"先看[场景设计](../场景/{scene}.md)。", "")
    intro = (
        "@Chrome 只操作已登录的 Chrome 网页，通过网页控件下载。"
        "禁止桌面截图控制。遇到登录、验证码、付费、升级或额度提示立即停止并告知用户。"
        "已登记的合格素材跳过，保留已有文件。完成后输出实际绝对路径、服务和生成时间清单。\n\n"
    )
    output = ROOT.parent / f"Chrome-{scene}.md"
    output.write_text(intro + guide, encoding="utf-8")
    print(output)


def ego_instructions(scene):
    folder = ROOT.parent / "downloads" / scene
    folder.mkdir(parents=True, exist_ok=True)
    guide = (ROOT.parent.parent / "提示词" / f"{scene}.md").read_text(encoding="utf-8")
    guide = guide.replace(f"local/downloads/{scene}", str(folder))
    guide = guide.replace(f"先看[场景设计](../场景/{scene}.md)。", "")
    intro = (
        "使用 `ego-browser nodejs` 操作已登录的 ChatGPT 与 Gemini 网页，禁止桌面截图式控制。"
        "先用 `await profiles()` 确认 ChatGPT 与 Gemini 分别所在的浏览器 Profile，"
        "再用 `createTaskSpace(name, { profileId })` 分别建立任务空间。\n"
        "- ChatGPT 图像：每张图新建聊天，点「添加文件等内容 → 创建图像」提交提示词；"
        "生成完成后从当前可见（`getBoundingClientRect().width > 50`）的 `main img` 读取 `blob:` 地址，"
        "用 `page.fetch(src, { saveAs })` 保存原图。\n"
        "- Gemini 视频：每段视频新建聊天，点「Upload & tools → Create video」并上传对应首帧与人物参考图后提交；"
        "生成完成后读取 `video.src`，在临时标签页用 `waitForEvent('download')` 配合 `goto(videoSrc)` 保存 MP4 后关闭临时标签页。\n"
        "- 遇到登录、验证码、浏览器权限弹窗、付费、升级或额度提示立即停手交由用户处理，不得绕过或修改浏览器权限。\n"
        "- 单个素材不合格最多重试 2 次（保留原件并附提示词文档中的重试补充句）。"
        "完成后关闭任务空间（`task.finish({ keep: [] })`），并输出绝对路径、服务与生成时间清单。\n\n"
    )
    output = ROOT.parent / f"Ego-{scene}.md"
    output.write_text(intro + guide, encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("plan")
    action.add_parser("ego")
    action.add_parser("chrome")
    action.add_parser("prompts")
    collect = action.add_parser("collect")
    collect.add_argument("camera", choices=("a", "b", "c"))
    collect.add_argument("kind", choices=("reference", "frame", "video"))
    collect.add_argument("file", type=Path)
    collect.add_argument("--service", required=True, choices=("ChatGPT", "Gemini"))
    collect.add_argument("--generated-at", required=True, help="ISO 8601 timestamp with timezone")
    action.add_parser("pack")
    args = parser.parse_args()
    plan = design(args.scene)
    if args.action == "ego":
        ego_instructions(args.scene)
        return
    if args.action == "chrome":
        chrome_instructions(args.scene)
        return
    if args.action == "prompts":
        print(prompt_document(plan), end="")
        return
    root = ROOT / args.scene
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    save(root / "gt-planned.json", plan)
    if args.action == "plan":
        for camera, entry in plan["cameras"].items():
            entry["pending"] = [
                kind for kind in ("reference", "frame", "video")
                if (kind != "reference" or entry["reference"])
                and (entry["reference"] if kind == "reference" else f"{camera}-{kind}") not in manifest
            ]
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    elif args.action == "collect":
        entry = plan["cameras"][args.camera]
        key = entry["reference"] if args.kind == "reference" else f"{args.camera}-{args.kind}"
        if not key or key in manifest:
            parser.error("该素材无需登记或已登记")
        suffix = args.file.suffix.lower()
        if suffix not in ((".mp4",) if args.kind == "video" else (".png", ".jpg", ".jpeg", ".webp")):
            parser.error("文件格式与素材类型不符")
        if args.kind == "video" and args.service != "Gemini":
            parser.error("视频来源须为 Gemini")
        generated = datetime.fromisoformat(args.generated_at)
        if generated.tzinfo is None:
            parser.error("生成时间需要时区")
        media = root / (entry["video_file"] if args.kind == "video" else key + suffix)
        shutil.copyfile(args.file, media)
        with media.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest[key] = dict(file=media.name, source=args.service, generated_at=generated.isoformat(),
                             prompt=entry["prompts"][args.kind],
                             sha256=digest)
        save(manifest_path, manifest)
    else:
        ids = {camera: uuid5(NAMESPACE_URL, f"tracking31/{args.scene}/{camera}").hex
               for camera in plan["cameras"]}
        config = {}
        for camera, entry in plan["cameras"].items():
            media = root / manifest[f"{camera}-video"]["file"]
            if media.stat().st_size == 0:
                raise ValueError(f"空录像 {media}")
            subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(media),
                            "-map", "0:v:0", "-f", "null", "-"], check=True)
            probed = subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(media)],
                text=True,
            ).strip()
            duration = round(float(probed), 2) if probed else 10
            key = ids[camera]
            config[key] = dict(name=entry["name"], recorded_at=EPOCH + entry["start_s"],
                               duration=duration, media=key, neighbors=[ids[n] for n in entry["neighbors"]])
        workspace = root / "tracking"
        workspace.mkdir(exist_ok=True)
        for camera, key in ids.items():
            shutil.copyfile(root / manifest[f"{camera}-video"]["file"], workspace / (key + ".mp4"))
        save(workspace / "cameras.json", config)
        save(root / "camera-ids.json", ids)
        print(workspace)


if __name__ == "__main__":
    main()
