"""Prepare a local Chrome generation queue and assemble a Tracking 3.1 workspace."""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from scenes import DECOY, SCENES, TARGET

ROOT = Path(__file__).resolve().parents[1] / "workspace" / "generated"
EPOCH = datetime(2026, 1, 1, 0, tzinfo=timezone.utc).timestamp()


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def design(scene):
    location, cameras = SCENES[scene]
    entries = {}
    events = []
    for camera, name, start, visible, neighbors in cameras:
        decoy = scene == "lookalike" and camera == "c"
        actor = TARGET if visible else DECOY if decoy else "空场"
        interval = visible or ((2, 7, "左", "右") if decoy else None)
        motion = "全程无人"
        if interval:
            begin, end, entry, exit_side = interval
            motion = f"片内 {begin} 秒从画面{entry}侧入画，{end} 秒从{exit_side}侧触边出画，前后保持空场。人物为{actor}。"
            events.append(dict(camera=camera, identity="decoy" if decoy else "target",
                               start_s=start + begin, end_s=start + end,
                               entry=entry, exit=exit_side))
        style = (f"{location}，机位{name}，16:9，固定高位斜俯拍安防摄像头，"
                 "保留完整通行区域和画面左右边界，普通照明，轻压缩，无运镜、无切镜、无真实标识。")
        entries[camera] = dict(name=name, start_s=start, neighbors=neighbors, prompts={
            "reference": f"生成虚构成年人物全身参考图，正面与背面并列，衣服颜色和包保持一致。{actor}。",
            "frame": style + "生成无人首帧。保持各机位画面独立，右上角留空给后期时钟。",
            "video": style + "以附件空场作为首帧。有人物参考时复用同一服装、体型、鞋和包。"
            + motion + "生成单段 8 秒录像，锁定背景、曝光和透视，全程无声，不绘制时钟。",
        }, reference="decoy" if decoy else "target" if visible else None)
    targets = [event for event in events if event["identity"] == "target"]
    return dict(scene=scene, location=location, epoch=EPOCH, cameras=entries,
                seed="a", expected_branches=[["b", "c"]] if scene == "fork" else [],
                expected_last=max(targets, key=lambda event: event["end_s"]),
                events=events, status="planned")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("plan")
    collect = action.add_parser("collect")
    collect.add_argument("camera", choices=("a", "b", "c"))
    collect.add_argument("kind", choices=("reference", "frame", "video"))
    collect.add_argument("file", type=Path)
    collect.add_argument("--service", required=True, choices=("ChatGPT", "Gemini"))
    collect.add_argument("--generated-at", required=True, help="ISO 8601 timestamp with timezone")
    action.add_parser("pack")
    args = parser.parse_args()
    plan = design(args.scene)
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
        media = root / (key + suffix)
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
            key = ids[camera]
            config[key] = dict(name=entry["name"], recorded_at=EPOCH + entry["start_s"],
                               duration=8, media=key, neighbors=[ids[n] for n in entry["neighbors"]])
        workspace = root / "tracking"
        workspace.mkdir(exist_ok=True)
        for camera, key in ids.items():
            shutil.copyfile(root / manifest[f"{camera}-video"]["file"], workspace / (key + ".mp4"))
        save(workspace / "cameras.json", config)
        save(root / "camera-ids.json", ids)
        print(workspace)


if __name__ == "__main__":
    main()
