#!/usr/bin/env python3
"""Pack 12-camera or staged-subset videos of `商场走失` into an independent Tracking 3.1 `--data` workspace.

Features:
- Dynamically reads both current and updated plans (`scenes.py`, wrapped `cameras-planned.json`,
  flat UUID `cameras.json`-style plans, or `gt-planned.json`-style camera lists).
- Supports all 12 cameras or any specified subset (`--cameras M02/03/04/05/08`, `m02,m03,...`),
  plus incremental multi-stage `--merge` into a `pack_mall`-initialized `--data` directory.
- Emits Tracking 3.1 flat `{uuid_hex: {name, recorded_at, duration, media, neighbors}}` `cameras.json`
  with `<media.hex>.mp4` files, direct subset UUID adjacency (default does NOT cross omitted hops such
  as M04 -> missing M07 -> M08; M08 is verified independently for occlusion, and bridging must never
  substitute for real cross-floor / full-link testing), and explicit Beijing time (`UTC+08:00`).
- Verifies full-stream FFmpeg decoding (`-xerror`) and writes `ffprobe` measured duration.
- Refuses to overwrite existing workspaces or existing camera videos with different content.
- Requires `--temporary-test` when using external real videos for smoke validation and stamps clear
  non-mall provenance markers so temporary test packs can never masquerade as mall videos.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import NAMESPACE_URL, UUID, uuid5

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
BJT = timezone(timedelta(hours=8), name="UTC+08:00")
DEFAULT_SCENE_ID = "mall_missing_child"
DEFAULT_EPOCH_ISO = "2026-01-01T10:00:00+08:00"
CAM_ID_RE = re.compile(r"(?<![A-Za-z0-9])([Mm])(\d{1,2})(?![A-Za-z0-9])")
TEMP_TEST_BANNER = (
    "临时真实视频测试输入（非商场走失场景生成视频）：仅用于验证 pack_mall.py 与 Tracking 3.1 读取链路，严禁冒充商场视频。"
)


@dataclass(frozen=True)
class CameraPlan:
    camera_id: str
    uuid_hex: str
    name: str
    floor: str | None
    recorded_at: float
    recorded_at_beijing: str
    neighbors: tuple[str, ...]  # canonical camera_ids


@dataclass(frozen=True)
class LoadedPlan:
    source: str
    scene_id: str
    epoch_ts: float
    epoch_beijing: str
    cameras: dict[str, CameraPlan]  # ordered by plan order, keyed by canonical camera_id
    subsets: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class VideoInspection:
    source_path: str
    sha256: str
    size_bytes: int
    codec_name: str
    codec_tag: str
    width: int
    height: int
    r_frame_rate: str
    probed_duration_s: float
    duration_s: float
    decoded_frames: int


def parse_beijing_datetime(value: str | int | float) -> float:
    """Parse numeric epoch seconds or ISO-8601 string (naive treated as Beijing time UTC+08:00)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        if not math.isfinite(ts):
            raise ValueError(f"非有限时间戳: {value!r}")
        return ts
    if isinstance(value, str):
        text = value.strip()
        try:
            ts = float(text)
        except ValueError:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=BJT)
            ts = dt.timestamp()
        if not math.isfinite(ts):
            raise ValueError(f"非有限时间: {value!r}")
        return ts
    raise ValueError(f"不支持的时间格式: {value!r}")


def format_beijing_iso(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=BJT)
    whole = int(round(ts))
    if abs(ts - whole) < 1e-6:
        return datetime.fromtimestamp(whole, tz=BJT).isoformat(timespec="seconds")
    return dt.isoformat(timespec="milliseconds")


def to_uuid_hex(value: str) -> str | None:
    try:
        return UUID(str(value).strip()).hex
    except (ValueError, AttributeError, TypeError):
        return None


def normalize_cam_code(token: str) -> str:
    raw = token.strip()
    m = re.fullmatch(r"[Mm]?(\d{1,2})", raw)
    if m:
        return f"m{int(m.group(1)):02d}"
    return raw.lower()


def atomic_write_json(path: Path, payload: object) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _infer_camera_id(
    raw_key: str | None,
    entry: dict,
    uuid_to_cid: dict[str, str],
    scene_id: str,
    fallback_index: int,
) -> str:
    for field in ("camera_id", "id", "code"):
        val = entry.get(field)
        if isinstance(val, str) and val.strip():
            return normalize_cam_code(val)
    if raw_key:
        hx = to_uuid_hex(raw_key)
        if hx and hx in uuid_to_cid:
            return uuid_to_cid[hx]
        if not hx:
            return normalize_cam_code(raw_key)
        for idx in range(1, 100):
            cand = f"m{idx:02d}"
            if uuid5(NAMESPACE_URL, f"tracking31/{scene_id}/{cand}").hex == hx:
                return cand
    name = str(entry.get("name", ""))
    matches = CAM_ID_RE.findall(name)
    if matches:
        _, digits = matches[-1]
        return f"m{int(digits):02d}"
    return f"m{fallback_index:02d}"


def _normalize_plan_entries(
    raw_entries: list[tuple[str | None, dict]],
    explicit_ids: dict[str, str],
    scene_id: str,
    epoch_ts: float,
    source: str,
    raw_subsets: dict | None = None,
) -> LoadedPlan:
    cid_to_uuid: dict[str, str] = {}
    uuid_to_cid: dict[str, str] = {}
    for cid_raw, uid_raw in explicit_ids.items():
        cid = normalize_cam_code(cid_raw)
        hx = to_uuid_hex(uid_raw)
        if not hx:
            raise ValueError(f"规划中的 camera_ids[{cid_raw!r}] 不是合法 UUID: {uid_raw!r}")
        cid_to_uuid[cid] = hx
        uuid_to_cid[hx] = cid

    prelim: list[tuple[str, str, dict]] = []
    seen_cids: set[str] = set()
    seen_uuids: set[str] = set()

    for idx, (raw_key, entry) in enumerate(raw_entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"规划机位项须为对象: {entry!r}")
        cid = _infer_camera_id(raw_key, entry, uuid_to_cid, scene_id, idx)
        if cid in seen_cids:
            raise ValueError(f"规划中存在重复机位 ID: {cid}")

        hx = (
            cid_to_uuid.get(cid)
            or to_uuid_hex(raw_key or "")
            or to_uuid_hex(entry.get("uuid", ""))
            or to_uuid_hex(entry.get("media", ""))
            or uuid5(NAMESPACE_URL, f"tracking31/{scene_id}/{cid}").hex
        )
        if hx in seen_uuids:
            raise ValueError(f"规划中存在重复机位 UUID: {hx}")

        seen_cids.add(cid)
        seen_uuids.add(hx)
        cid_to_uuid[cid] = hx
        uuid_to_cid[hx] = cid
        prelim.append((cid, hx, entry))

    if not prelim:
        raise ValueError(f"规划文件未定义任何机位: {source}")

    cameras: dict[str, CameraPlan] = {}
    for cid, hx, entry in prelim:
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ValueError(f"机位 {cid} 缺少名称 name")

        if "recorded_at" in entry and entry["recorded_at"] is not None:
            rec_ts = parse_beijing_datetime(entry["recorded_at"])
        elif "recorded_at_beijing" in entry and entry["recorded_at_beijing"] is not None:
            rec_ts = parse_beijing_datetime(entry["recorded_at_beijing"])
        elif "recorded_at_iso" in entry and entry["recorded_at_iso"] is not None:
            rec_ts = parse_beijing_datetime(entry["recorded_at_iso"])
        elif "beijing_time" in entry and entry["beijing_time"] is not None:
            rec_ts = parse_beijing_datetime(entry["beijing_time"])
        else:
            offset_raw = entry.get("start_s", entry.get("offset_s", entry.get("offset", 0)))
            offset_val = float(offset_raw)
            if not math.isfinite(offset_val):
                raise ValueError(f"机位 {cid} 的时间偏移无效: {offset_raw!r}")
            rec_ts = epoch_ts + offset_val

        raw_neighbors = entry.get("neighbors", [])
        if not isinstance(raw_neighbors, (list, tuple)):
            raise ValueError(f"机位 {cid} 的 neighbors 须为列表")
        norm_neighbors: list[str] = []
        for nb in raw_neighbors:
            nb_str = str(nb).strip()
            nb_hx = to_uuid_hex(nb_str)
            if nb_hx:
                if nb_hx not in uuid_to_cid:
                    raise ValueError(f"机位 {cid} 引用了未知邻接 UUID: {nb_str}")
                target_cid = uuid_to_cid[nb_hx]
            else:
                target_cid = normalize_cam_code(nb_str)
                if target_cid not in cid_to_uuid:
                    raise ValueError(f"机位 {cid} 引用了未知邻接机位: {nb_str}")
            if target_cid != cid and target_cid not in norm_neighbors:
                norm_neighbors.append(target_cid)

        floor = str(entry["floor"]).strip() if entry.get("floor") is not None else None
        cameras[cid] = CameraPlan(
            camera_id=cid,
            uuid_hex=hx,
            name=name,
            floor=floor,
            recorded_at=rec_ts,
            recorded_at_beijing=format_beijing_iso(rec_ts),
            neighbors=tuple(norm_neighbors),
        )

    subsets: dict[str, tuple[str, ...]] = {}
    if isinstance(raw_subsets, dict):
        for sub_name, members in raw_subsets.items():
            if isinstance(members, (list, tuple)):
                resolved = tuple(
                    dict.fromkeys(
                        uuid_to_cid[to_uuid_hex(str(m))]
                        if to_uuid_hex(str(m)) in uuid_to_cid
                        else normalize_cam_code(str(m))
                        for m in members
                    )
                )
                if all(c in cameras for c in resolved):
                    subsets[str(sub_name).strip().lower()] = resolved

    return LoadedPlan(
        source=source,
        scene_id=scene_id,
        epoch_ts=epoch_ts,
        epoch_beijing=format_beijing_iso(epoch_ts),
        cameras=cameras,
        subsets=subsets,
    )


def load_plan_from_py(py_path: Path) -> LoadedPlan:
    spec = importlib.util.spec_from_file_location("mall_scenes_plan", py_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载规划脚本: {py_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    scene_id = str(getattr(module, "SCENE_ID", DEFAULT_SCENE_ID))
    if hasattr(module, "EPOCH_ISO") and getattr(module, "EPOCH_ISO") is not None:
        epoch_ts = parse_beijing_datetime(getattr(module, "EPOCH_ISO"))
    elif hasattr(module, "EPOCH_TS") and getattr(module, "EPOCH_TS") is not None:
        epoch_ts = parse_beijing_datetime(getattr(module, "EPOCH_TS"))
    elif hasattr(module, "EPOCH") and getattr(module, "EPOCH") is not None:
        epoch_ts = parse_beijing_datetime(getattr(module, "EPOCH"))
    else:
        epoch_ts = parse_beijing_datetime(DEFAULT_EPOCH_ISO)

    explicit_ids: dict[str, str] = {}
    if isinstance(getattr(module, "CAMERA_IDS", None), dict):
        explicit_ids.update(getattr(module, "CAMERA_IDS"))

    built_cfg = None
    builder = getattr(module, "build_tracking31_cameras_config", None)
    if callable(builder):
        try:
            built_cfg = builder()
        except TypeError:
            built_cfg = None
        if isinstance(built_cfg, dict) and isinstance(built_cfg.get("camera_ids"), dict):
            explicit_ids.update(built_cfg["camera_ids"])

    raw_cameras = getattr(module, "CAMERAS", None)
    raw_entries: list[tuple[str | None, dict]] = []
    if isinstance(raw_cameras, (list, tuple)):
        raw_entries = [(None, dict(item)) for item in raw_cameras]
    elif isinstance(raw_cameras, dict):
        raw_entries = [(str(k), dict(v)) for k, v in raw_cameras.items()]
    elif isinstance(built_cfg, dict):
        cam_map = built_cfg.get("cameras") if isinstance(built_cfg.get("cameras"), dict) else built_cfg
        raw_entries = [(str(k), dict(v)) for k, v in cam_map.items() if isinstance(v, dict)]
    else:
        raise ValueError(f"规划脚本未提供 CAMERAS 或 build_tracking31_cameras_config: {py_path}")

    raw_subsets = getattr(module, "SUBSETS", None) or getattr(module, "STAGES", None)
    return _normalize_plan_entries(
        raw_entries=raw_entries,
        explicit_ids=explicit_ids,
        scene_id=scene_id,
        epoch_ts=epoch_ts,
        source=str(py_path),
        raw_subsets=raw_subsets if isinstance(raw_subsets, dict) else None,
    )


def load_plan_from_json(json_path: Path) -> LoadedPlan:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"JSON 规划顶层须为对象: {json_path}")

    scene_id = str(raw.get("scene_id", raw.get("scene", DEFAULT_SCENE_ID)))
    epoch_raw = raw.get("epoch_iso", raw.get("epoch_beijing", raw.get("epoch_ts", raw.get("epoch"))))
    epoch_ts = parse_beijing_datetime(epoch_raw) if epoch_raw is not None else parse_beijing_datetime(DEFAULT_EPOCH_ISO)

    explicit_ids = dict(raw["camera_ids"]) if isinstance(raw.get("camera_ids"), dict) else {}
    raw_subsets = raw.get("subsets") or raw.get("stages")

    if "cameras" in raw and isinstance(raw["cameras"], dict):
        raw_entries = [(str(k), dict(v)) for k, v in raw["cameras"].items()]
    elif "cameras" in raw and isinstance(raw["cameras"], list):
        raw_entries = [(None, dict(v)) for v in raw["cameras"]]
    else:
        if "events" in raw and "expected_target_path" in raw and "cameras" not in raw:
            raise ValueError(
                f"文件 {json_path} 是 GT 真值文件而非机位拓扑规划，请传入 scenes.py 或 cameras-planned.json"
            )
        meta_keys = {
            "scene_id", "scene", "scene_name", "epoch_iso", "epoch_beijing",
            "epoch_ts", "epoch", "camera_ids", "subsets", "stages", "status",
        }
        raw_entries = [
            (str(k), dict(v))
            for k, v in raw.items()
            if k not in meta_keys and isinstance(v, dict) and ("name" in v or "neighbors" in v)
        ]

    return _normalize_plan_entries(
        raw_entries=raw_entries,
        explicit_ids=explicit_ids,
        scene_id=scene_id,
        epoch_ts=epoch_ts,
        source=str(json_path),
        raw_subsets=raw_subsets if isinstance(raw_subsets, dict) else None,
    )


def load_plan(plan_path: Path | None = None) -> LoadedPlan:
    if plan_path is None:
        default_py = HERE / "scenes.py"
        default_json = HERE / "cameras-planned.json"
        if default_py.is_file():
            return load_plan_from_py(default_py)
        if default_json.is_file():
            return load_plan_from_json(default_json)
        raise FileNotFoundError(f"未找到默认规划文件: {default_py} 或 {default_json}")

    resolved = plan_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"规划文件不存在: {plan_path}")
    if resolved.suffix.lower() == ".py":
        return load_plan_from_py(resolved)
    return load_plan_from_json(resolved)


def resolve_camera_subset(plan: LoadedPlan, selectors: list[str] | None) -> list[str]:
    if not selectors:
        return list(plan.cameras.keys())

    uuid_to_cid = {cam.uuid_hex: cid for cid, cam in plan.cameras.items()}
    tokens: list[str] = []
    for item in selectors:
        for part in re.split(r"[,/\s]+", item.strip()):
            if part:
                tokens.append(part)

    if not tokens:
        return list(plan.cameras.keys())

    requested: set[str] = set()
    for token in tokens:
        low = token.lower()
        if low in ("all", "*"):
            return list(plan.cameras.keys())
        if low in plan.subsets:
            requested.update(plan.subsets[low])
            continue
        hx = to_uuid_hex(token)
        if hx and hx in uuid_to_cid:
            requested.add(uuid_to_cid[hx])
            continue
        cid = normalize_cam_code(token)
        if cid not in plan.cameras:
            valid = ", ".join(plan.cameras.keys())
            raise ValueError(f"未知机位 {token!r}（当前规划支持: {valid}）")
        requested.add(cid)

    # Return in canonical plan order
    return [cid for cid in plan.cameras if cid in requested]


def compute_subset_neighbors(
    plan: LoadedPlan,
    active_cids: set[str],
    bridge_omitted: bool = False,
) -> dict[str, list[str]]:
    """Compute flat UUID neighbor lists for `active_cids`.

    - Default (`bridge_omitted=False`): direct planned neighbors filtered to `active_cids`.
    - Optional (`bridge_omitted=True`): if a planned neighbor is omitted from `active_cids`,
      contracts omitted intermediate hops via BFS without traversing through active cameras.
    """
    result: dict[str, list[str]] = {}
    for cid in plan.cameras:
        if cid not in active_cids:
            continue
        cam = plan.cameras[cid]
        if not bridge_omitted:
            nbs = [
                plan.cameras[nb].uuid_hex
                for nb in cam.neighbors
                if nb in active_cids and nb != cid
            ]
        else:
            nbs = []
            visited_omitted: set[str] = set()
            queue = deque(cam.neighbors)
            while queue:
                curr = queue.popleft()
                if curr == cid or curr not in plan.cameras:
                    continue
                if curr in active_cids:
                    uid = plan.cameras[curr].uuid_hex
                    if uid not in nbs:
                        nbs.append(uid)
                elif curr not in visited_omitted:
                    visited_omitted.add(curr)
                    queue.extend(plan.cameras[curr].neighbors)
        result[cid] = nbs
    return result


def inspect_and_decode_video(
    video_path: Path,
    cache: dict[tuple[str, str], VideoInspection],
) -> VideoInspection:
    if not video_path.is_file():
        raise FileNotFoundError(f"录像文件不存在: {video_path}")
    size_bytes = video_path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"空录像文件: {video_path}")

    resolved = str(video_path.resolve())
    digest = sha256_file(video_path)
    cache_key = (resolved, digest)
    if cache_key in cache:
        return cache[cache_key]

    probe_proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,codec_tag_string,width,height,r_frame_rate,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            resolved,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe_proc.returncode != 0:
        err = probe_proc.stderr.strip() or "ffprobe 执行失败"
        raise ValueError(f"ffprobe 读取失败 ({video_path}): {err}")

    probe_data = json.loads(probe_proc.stdout or "{}")
    streams = probe_data.get("streams") or []
    if not streams:
        raise ValueError(f"未检测到视频流: {video_path}")
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"视频分辨率无效 ({width}x{height}): {video_path}")

    raw_dur_str = (probe_data.get("format") or {}).get("duration") or stream.get("duration")
    if raw_dur_str is None:
        raise ValueError(f"无法从 ffprobe 获取实测时长: {video_path}")
    probed_duration = float(raw_dur_str)
    if not math.isfinite(probed_duration) or probed_duration <= 0:
        raise ValueError(f"实测时长非正数 ({probed_duration}): {video_path}")
    duration_s = round(probed_duration, 2)
    if not (1.0 <= duration_s <= 300.0):
        raise ValueError(
            f"实测时长 {duration_s}s 超出 Tracking 3.1 允许范围 [1, 300] 秒: {video_path}"
        )

    decode_proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-progress",
            "pipe:1",
            "-nostats",
            "-i",
            resolved,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if decode_proc.returncode != 0 or decode_proc.stderr.strip():
        err = decode_proc.stderr.strip() or f"exit={decode_proc.returncode}"
        raise ValueError(f"全片解码校验失败 ({video_path}): {err}")

    decoded_frames = 0
    saw_end = False
    for line in decode_proc.stdout.splitlines():
        if line.startswith("frame="):
            decoded_frames = int(line.split("=", 1)[1].strip())
        elif line.strip() == "progress=end":
            saw_end = True
    if not saw_end or decoded_frames <= 0:
        raise ValueError(f"视频解码帧数为 0 或未完整结束 ({video_path})")

    info = VideoInspection(
        source_path=resolved,
        sha256=digest,
        size_bytes=size_bytes,
        codec_name=str(stream.get("codec_name") or "unknown"),
        codec_tag=str(stream.get("codec_tag_string") or ""),
        width=width,
        height=height,
        r_frame_rate=str(stream.get("r_frame_rate") or ""),
        probed_duration_s=round(probed_duration, 6),
        duration_s=duration_s,
        decoded_frames=decoded_frames,
    )
    cache[cache_key] = info
    return info


def resolve_video_sources(
    selected_cids: list[str],
    plan: LoadedPlan,
    videos_dir: Path | None,
    video_kv: list[str],
    video_map_path: Path | None,
) -> dict[str, Path]:
    explicit: dict[str, Path] = {}
    default_fallback: Path | None = None
    uuid_to_cid = {cam.uuid_hex: cid for cid, cam in plan.cameras.items()}

    if video_map_path is not None:
        raw_map = json.loads(video_map_path.read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            raise ValueError(f"--video-map 顶层须为 JSON 对象: {video_map_path}")
        base = video_map_path.resolve().parent
        for k, v in raw_map.items():
            p = Path(str(v))
            if not p.is_absolute():
                p = (REPO_ROOT / p) if (REPO_ROOT / p).is_file() else (base / p)
            if str(k).strip().lower() in ("default", "*"):
                default_fallback = p
                continue
            hx = to_uuid_hex(str(k))
            cid = uuid_to_cid[hx] if (hx and hx in uuid_to_cid) else normalize_cam_code(str(k))
            explicit[cid] = p

    for item in video_kv:
        if "=" not in item:
            raise ValueError(f"--video 参数格式应为 CAM=PATH，收到: {item!r}")
        k, v = item.split("=", 1)
        p = Path(v).expanduser()
        if str(k).strip().lower() in ("default", "*"):
            default_fallback = p
            continue
        hx = to_uuid_hex(k)
        cid = uuid_to_cid[hx] if (hx and hx in uuid_to_cid) else normalize_cam_code(k)
        explicit[cid] = p

    search_dir = videos_dir if videos_dir is not None else (HERE / "local" / "videos")
    dir_manifest: dict = {}
    if search_dir.is_dir() and (search_dir / "manifest.json").is_file():
        loaded = json.loads((search_dir / "manifest.json").read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            dir_manifest = loaded

    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for cid in selected_cids:
        if cid in explicit:
            cand = explicit[cid]
            if cand.suffix.lower() != ".mp4":
                raise ValueError(f"机位 {cid} 的输入录像须为 .mp4 文件: {cand}")
            resolved[cid] = cand
            continue

        found: Path | None = None
        if search_dir.is_dir():
            for mkey in (f"{cid}_video", f"{cid}-video", cid, cid.upper()):
                entry = dir_manifest.get(mkey)
                if isinstance(entry, dict) and entry.get("file"):
                    mp = search_dir / str(entry["file"])
                    if mp.is_file():
                        found = mp
                        break
            if found is None:
                for pattern in (
                    f"{cid}_video.mp4",
                    f"{cid}-video.mp4",
                    f"{cid}.mp4",
                    f"{cid.upper()}_video.mp4",
                    f"{cid.upper()}-video.mp4",
                    f"{cid.upper()}.mp4",
                ):
                    mp = search_dir / pattern
                    if mp.is_file():
                        found = mp
                        break

        if found is None and default_fallback is not None:
            found = default_fallback

        if found is None:
            missing.append(cid)
        else:
            if found.suffix.lower() != ".mp4":
                raise ValueError(f"机位 {cid} 的输入录像须为 .mp4 文件: {found}")
            resolved[cid] = found

    if missing:
        raise FileNotFoundError(
            f"以下请求导入的机位缺少 MP4 视频: {', '.join(missing)}（查找目录: {search_dir}）"
        )
    return resolved


def check_protected_data_dir(data_dir: Path) -> None:
    resolved = data_dir.resolve()
    forbidden = {
        REPO_ROOT.resolve(),
        HERE.resolve(),
        (HERE / "local").resolve(),
        (HERE / "local" / "videos").resolve(),
        (HERE / "local" / "frames").resolve(),
        (HERE / "local" / "renders").resolve(),
        (HERE / "local" / "backup_v1").resolve(),
        (REPO_ROOT / "3.1").resolve(),
        (REPO_ROOT / "3.1" / "workspace").resolve(),
        (REPO_ROOT / "3.1" / "workspace-review").resolve(),
        (REPO_ROOT / "3.0").resolve(),
    }
    runs_5 = REPO_ROOT / "数据集生成研究" / "local" / "runs"
    if runs_5.is_dir():
        for child in runs_5.iterdir():
            forbidden.add(child.resolve())
            forbidden.add((child / "tracking").resolve())

    if resolved in forbidden or (REPO_ROOT / "3.0").resolve() in resolved.parents:
        raise ValueError(f"目标 --data 属于受保护旧数据目录，拒绝写入: {resolved}")


def validate_tracking31_contract(cameras_cfg: dict[str, dict], data_dir: Path) -> None:
    """Self-check exact Tracking 3.1 `server.py` `/api/cameras` + `asset()` contract."""
    if not isinstance(cameras_cfg, dict) or not cameras_cfg:
        raise ValueError("生成的 cameras.json 为空或非扁平字典")
    for key, cam in cameras_cfg.items():
        if to_uuid_hex(key) != key:
            raise ValueError(f"顶层机位键不是 32 位小写 UUID hex: {key!r}")
        if not isinstance(cam, dict):
            raise ValueError(f"机位 {key} 配置不是字典")
        if not str(cam.get("name", "")).strip():
            raise ValueError(f"机位 {key} 名称为空")
        rec = cam.get("recorded_at")
        if not isinstance(rec, (int, float)) or isinstance(rec, bool) or not math.isfinite(rec):
            raise ValueError(f"机位 {key} recorded_at 无效: {rec!r}")
        dur = cam.get("duration")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool) or not (1 <= dur <= 300):
            raise ValueError(f"机位 {key} duration 超出 [1, 300]: {dur!r}")
        media = cam.get("media")
        if to_uuid_hex(media) != media:
            raise ValueError(f"机位 {key} media 不是 32 位小写 UUID hex: {media!r}")
        mp4 = data_dir / f"{media}.mp4"
        if not mp4.is_file() or mp4.stat().st_size <= 0:
            raise ValueError(f"机位 {key} 缺少对应录像文件: {mp4}")
        neighbors = cam.get("neighbors")
        if not isinstance(neighbors, list):
            raise ValueError(f"机位 {key} neighbors 不是列表")
        for nb in neighbors:
            if to_uuid_hex(nb) != nb or nb == key or nb not in cameras_cfg:
                raise ValueError(f"机位 {key} 含有非法邻接 UUID: {nb!r}")


def default_data_dir(selected_cids: list[str], total_count: int, temporary_test: bool) -> Path:
    stamp = datetime.now(tz=BJT).strftime("%Y%m%d_%H%M%S")
    tag = "all12" if len(selected_cids) == total_count else "_".join(selected_cids)
    if temporary_test:
        return HERE / "local" / "tmp_real_video_smoke_not_mall" / f"{tag}_{stamp}"
    return HERE / "local" / "runs" / f"mall_{tag}_{stamp}" / "tracking"


def pack_workspace(
    plan: LoadedPlan,
    selected_cids: list[str],
    video_sources: dict[str, Path],
    data_dir: Path,
    merge: bool = False,
    bridge_omitted: bool = False,
    temporary_test: bool = False,
) -> dict:
    check_protected_data_dir(data_dir)
    mall_videos_root = (HERE / "local" / "videos").resolve()

    if not temporary_test:
        for cid, src in video_sources.items():
            src_resolved = src.resolve()
            if mall_videos_root not in src_resolved.parents:
                raise ValueError(
                    f"机位 {cid} 输入视频 {src_resolved} 不在商场走失素材目录 {mall_videos_root} 内；"
                    "若使用已有真实视频做临时读取验证，请显式传入 --temporary-test（严禁冒充商场视频）。"
                )

    existing_cameras_cfg: dict[str, dict] = {}
    existing_manifest_cameras: dict[str, dict] = {}
    manifest_path = data_dir / "pack-manifest.json"
    cameras_json_path = data_dir / "cameras.json"

    if data_dir.exists() and any(data_dir.iterdir()):
        if not merge:
            raise FileExistsError(
                f"目标目录已存在且非空，为避免覆盖旧数据已终止: {data_dir}\n"
                "请指定全新的独立 --data 目录；若需向 pack_mall 已初始化目录分阶段追加机位，请显式加 --merge。"
            )
        if not manifest_path.is_file() or not cameras_json_path.is_file():
            raise ValueError(
                f"--merge 仅支持由 pack_mall.py 初始化的工作区（缺少 pack-manifest.json 或 cameras.json）: {data_dir}"
            )
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if bool(prev_manifest.get("is_temporary_test")) != bool(temporary_test):
            raise ValueError("禁止在同一 --data 目录混用 --temporary-test 临时测试视频与正式商场视频")
        existing_cameras_cfg = json.loads(cameras_json_path.read_text(encoding="utf-8"))
        existing_manifest_cameras = dict(prev_manifest.get("cameras") or {})

    decode_cache: dict[tuple[str, str], VideoInspection] = {}
    inspections: dict[str, VideoInspection] = {}
    for cid in selected_cids:
        insp = inspect_and_decode_video(video_sources[cid], decode_cache)
        cam = plan.cameras[cid]
        if merge and cid in existing_manifest_cameras:
            old_sha = existing_manifest_cameras[cid].get("sha256")
            if old_sha and old_sha != insp.sha256:
                raise FileExistsError(
                    f"分阶段 --merge 冲突：机位 {cid} ({cam.uuid_hex}) 已存在不同内容录像 "
                    f"(旧 sha256={old_sha[:12]}..., 新 sha256={insp.sha256[:12]}...)，拒绝覆盖旧数据。"
                )
        dest_mp4 = data_dir / f"{cam.uuid_hex}.mp4"
        if dest_mp4.exists():
            on_disk_sha = sha256_file(dest_mp4)
            if on_disk_sha != insp.sha256:
                raise FileExistsError(
                    f"目标文件已存在且内容不同，拒绝覆盖: {dest_mp4}"
                )
        inspections[cid] = insp

    data_dir.mkdir(parents=True, exist_ok=True)

    # Copy newly added videos via atomic temp file and verify copied SHA256
    for cid in selected_cids:
        cam = plan.cameras[cid]
        insp = inspections[cid]
        dest_mp4 = data_dir / f"{cam.uuid_hex}.mp4"
        if dest_mp4.is_file() and sha256_file(dest_mp4) == insp.sha256:
            continue
        tmp_mp4 = data_dir / f".{cam.uuid_hex}.mp4.tmp"
        shutil.copyfile(insp.source_path, tmp_mp4)
        copied_sha = sha256_file(tmp_mp4)
        if copied_sha != insp.sha256:
            tmp_mp4.unlink(missing_ok=True)
            raise ValueError(f"复制后 SHA256 校验不一致: {dest_mp4}")
        tmp_mp4.replace(dest_mp4)

    all_active_cids_set = set(existing_manifest_cameras.keys()) | set(selected_cids)
    # Keep canonical plan order for active cameras
    ordered_active_cids = [cid for cid in plan.cameras if cid in all_active_cids_set]
    neighbor_map = compute_subset_neighbors(plan, all_active_cids_set, bridge_omitted=bridge_omitted)

    new_cameras_cfg: dict[str, dict] = {}
    new_manifest_cameras: dict[str, dict] = {}

    for cid in ordered_active_cids:
        cam = plan.cameras[cid]
        uid = cam.uuid_hex
        media_hex = UUID(uid).hex
        if cid in inspections:
            insp = inspections[cid]
            duration_s = insp.duration_s
            manifest_entry = {
                "camera_id": cid,
                "uuid": uid,
                "media": media_hex,
                "media_file": f"{media_hex}.mp4",
                "name": cam.name,
                "floor": cam.floor,
                "recorded_at": cam.recorded_at,
                "recorded_at_beijing": cam.recorded_at_beijing,
                "recorded_end_beijing": format_beijing_iso(cam.recorded_at + insp.probed_duration_s),
                "duration": duration_s,
                "probed_duration_s": insp.probed_duration_s,
                "decoded_frames": insp.decoded_frames,
                "codec_name": insp.codec_name,
                "codec_tag": insp.codec_tag,
                "width": insp.width,
                "height": insp.height,
                "r_frame_rate": insp.r_frame_rate,
                "size_bytes": insp.size_bytes,
                "sha256": insp.sha256,
                "source_video": insp.source_path,
                "is_temporary_test_video": bool(temporary_test),
                "planned_neighbors": list(cam.neighbors),
                "active_neighbors_uuid": neighbor_map[cid],
                "active_neighbors_camera_id": [
                    next(k for k, v in plan.cameras.items() if v.uuid_hex == nuid)
                    for nuid in neighbor_map[cid]
                ],
            }
        else:
            prev_info = dict(existing_manifest_cameras[cid])
            prev_cam_cfg = existing_cameras_cfg[uid]
            duration_s = float(prev_cam_cfg["duration"])
            prev_info.update(
                name=cam.name,
                floor=cam.floor,
                recorded_at=cam.recorded_at,
                recorded_at_beijing=cam.recorded_at_beijing,
                planned_neighbors=list(cam.neighbors),
                active_neighbors_uuid=neighbor_map[cid],
                active_neighbors_camera_id=[
                    next(k for k, v in plan.cameras.items() if v.uuid_hex == nuid)
                    for nuid in neighbor_map[cid]
                ],
            )
            manifest_entry = prev_info

        new_cameras_cfg[uid] = {
            "name": cam.name,
            "recorded_at": cam.recorded_at,
            "duration": duration_s,
            "media": media_hex,
            "neighbors": neighbor_map[cid],
        }
        new_manifest_cameras[cid] = manifest_entry

    validate_tracking31_contract(new_cameras_cfg, data_dir)

    min_start = min(plan.cameras[c].recorded_at for c in ordered_active_cids)
    max_end = max(
        plan.cameras[c].recorded_at + float(new_manifest_cameras[c]["probed_duration_s"])
        for c in ordered_active_cids
    )

    pack_manifest = {
        "schema": "tracking31.pack_mall.v1",
        "packed_at_beijing": format_beijing_iso(datetime.now(tz=BJT).timestamp()),
        "timezone": "Asia/Shanghai (UTC+08:00)",
        "is_temporary_test": bool(temporary_test),
        "dataset_kind": (
            "temporary_real_video_smoke_test_not_mall"
            if temporary_test
            else "mall_missing_child_generated"
        ),
        "notice": (
            TEMP_TEST_BANNER
            if temporary_test
            else "星悦广场两层商场儿童走失场景独立 3.1 工作区"
        ),
        "plan_source": plan.source,
        "scene_id": plan.scene_id,
        "epoch_ts": plan.epoch_ts,
        "epoch_beijing": plan.epoch_beijing,
        "adjacency_mode": "bridge_omitted" if bridge_omitted else "direct_filtered",
        "imported_count": len(ordered_active_cids),
        "planned_total_count": len(plan.cameras),
        "imported_camera_ids": ordered_active_cids,
        "camera_ids": {cid: plan.cameras[cid].uuid_hex for cid in ordered_active_cids},
        "window_beijing": {
            "start_ts": min_start,
            "start_beijing": format_beijing_iso(min_start),
            "end_ts": round(max_end, 3),
            "end_beijing": format_beijing_iso(math.ceil(max_end)),
        },
        "cameras": new_manifest_cameras,
    }

    if temporary_test:
        marker = data_dir / "TEMPORARY_TEST_NOT_MALL.txt"
        marker.write_text(
            TEMP_TEST_BANNER
            + "\n"
            + f"packed_at_beijing: {pack_manifest['packed_at_beijing']}\n"
            + f"cameras: {', '.join(ordered_active_cids)}\n",
            encoding="utf-8",
        )

    atomic_write_json(cameras_json_path, new_cameras_cfg)
    atomic_write_json(manifest_path, pack_manifest)
    return pack_manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="将商场走失 12 路或指定子集录像校验解码后导入独立的 Tracking 3.1 --data 目录。"
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=None,
        help="规划文件路径（支持 scenes.py、当前嵌套 cameras-planned.json 或新版扁平 JSON；默认自动读取当前目录 scenes.py）",
    )
    parser.add_argument(
        "--cameras",
        nargs="*",
        default=None,
        help="指定导入的机位子集，如 'M02/03/04/05/08' 或 'm02,m03,m04,m05,m08' 或 'm03'；默认全部机位",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="独立的 Tracking 3.1 --data 输出目录（默认生成带时间戳的新目录，绝不覆盖 3.1/workspace 等旧数据）",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help="商场走失成片目录（默认: 数据集生成研究/商场走失/local/videos，查找 mXX_video.mp4 / mXX-video.mp4 / mXX.mp4）",
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        metavar="CAM=PATH",
        help="显式指定单路输入 MP4（可重复传入，如 --video m02=/path/to/clip.mp4，或 default=/path/to/clip.mp4）",
    )
    parser.add_argument(
        "--video-map",
        type=Path,
        default=None,
        help="JSON 映射文件路径（形如 {\"m02\": \"/path/a.mp4\", ...}）",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="向已由 pack_mall.py 初始化的独立 --data 目录分阶段追加新机位（自动重算已导入子集的扁平 UUID 邻接，拒绝覆盖已有不同录像）",
    )
    parser.add_argument(
        "--bridge-omitted",
        action="store_true",
        help="仅限拓扑连通性调试：桥接子集中未导入的中间节点（默认关闭；五路 M02/03/04/05/08 默认不从 M04 跨缺失 M07 到 M08，M08 独立验遮挡，禁止用桥接代替实测）",
    )
    parser.add_argument(
        "--temporary-test",
        action="store_true",
        help="声明本次使用已有真实视频作为临时测试输入（写入非商场视频标记，防止冒充商场成片）",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="仅解析规划并输出所选机位的扁平 UUID 邻接与北京时间，不读取或写入视频",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        plan = load_plan(args.plan)
        selected_cids = resolve_camera_subset(plan, args.cameras)

        if args.plan_only:
            active_set = set(selected_cids)
            nb_map = compute_subset_neighbors(plan, active_set, bridge_omitted=args.bridge_omitted)
            preview = {
                plan.cameras[cid].uuid_hex: {
                    "camera_id": cid,
                    "name": plan.cameras[cid].name,
                    "recorded_at": plan.cameras[cid].recorded_at,
                    "recorded_at_beijing": plan.cameras[cid].recorded_at_beijing,
                    "media": plan.cameras[cid].uuid_hex,
                    "neighbors": nb_map[cid],
                }
                for cid in selected_cids
            }
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return 0

        video_sources = resolve_video_sources(
            selected_cids=selected_cids,
            plan=plan,
            videos_dir=args.videos_dir,
            video_kv=args.video,
            video_map_path=args.video_map,
        )
        data_dir = (
            args.data
            if args.data is not None
            else default_data_dir(selected_cids, len(plan.cameras), args.temporary_test)
        ).resolve()

        manifest = pack_workspace(
            plan=plan,
            selected_cids=selected_cids,
            video_sources=video_sources,
            data_dir=data_dir,
            merge=args.merge,
            bridge_omitted=args.bridge_omitted,
            temporary_test=args.temporary_test,
        )

        summary = {
            "data_dir": str(data_dir),
            "cameras_json": str(data_dir / "cameras.json"),
            "pack_manifest": str(data_dir / "pack-manifest.json"),
            "is_temporary_test": manifest["is_temporary_test"],
            "notice": manifest["notice"],
            "plan_source": manifest["plan_source"],
            "imported_count": manifest["imported_count"],
            "imported_camera_ids": manifest["imported_camera_ids"],
            "window_beijing": manifest["window_beijing"],
            "run_3_1_cmd": f'sh 3.1/run.sh --data "{data_dir}"',
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"pack_mall.py 错误: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
