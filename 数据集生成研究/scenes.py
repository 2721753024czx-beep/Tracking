"""Load camera topology and planned visibility from the design documents."""

from pathlib import Path

DESIGNS = Path(__file__).resolve().parent / "场景"
SCENES = tuple(sorted(path.stem for path in DESIGNS.glob("*.md")))


def seconds(clock):
    minute, second = map(int, clock.split(":"))
    return minute * 60 + second


def load(scene):
    lines = (DESIGNS / f"{scene}.md").read_text(encoding="utf-8").splitlines()
    location = next(line for line in lines if line.startswith("场所为")).split("。")[0][3:]
    actors = next(line for line in lines if line.startswith("目标 T 为")).split("。")
    target = actors[0].removeprefix("目标 T 为")
    decoy = actors[1].removeprefix("干扰 D 为")
    views = next(line for line in lines if line.startswith('机位视野')).removeprefix('机位视野。').rstrip('。').split('；')
    frame_sources = dict(
        tuple(part.strip() for part in line.removeprefix("共视首帧依赖。").split("←"))
        for line in lines if line.startswith("共视首帧依赖。")
    )
    cameras = []
    for line in lines:
        if not line.startswith(("| a |", "| b |", "| c |")):
            continue
        camera, name, start, identity, enter, leave, neighbors = (
            item.strip() for item in line.strip("|").split("|")
        )
        start = seconds(start)
        interval = None
        if identity != "—":
            begin, entry = enter.split()
            end, exit_side = leave.split()
            interval = seconds(begin) - start, seconds(end) - start, entry, exit_side
        cameras.append((camera, name, start, identity, interval,
                        [] if neighbors == "—" else neighbors.split(", ")))
    view_by_camera = dict(zip(("a", "b", "c"), views, strict=True))
    return location, target, decoy, cameras, view_by_camera, frame_sources
