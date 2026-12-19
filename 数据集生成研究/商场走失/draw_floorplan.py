"""Draw a high-resolution 2-floor top-down overview map for the shopping mall
missing-child scenario (`商场走失`), directly reading geometry, 2F escalator cutout hole,
2F blind-zone baffle wall, M08 occlusion pillar, camera FOV cones, directed adjacency arrows,
and real 3D trajectories from `scenes.py`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Wedge

from scenes import (
    BUILDING,
    CAMERA_BY_ID,
    CAMERAS,
    TRAJECTORIES,
    camera_yaw_pitch_deg,
    hfov_deg,
)

plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "Songti SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def draw_floor_base(ax, floor: str) -> None:
    ax.set_xlim(-19.5, 19.5)
    ax.set_ylim(-15.5, 15.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7f8fa")

    # Outer shell (36m x 28m: X in [-18, 18], Y in [-14, 14])
    ax.add_patch(Rectangle((-18, -14), 36, 28, facecolor="#eef1f5", edgecolor="#2b3440", lw=2.2))

    at = BUILDING["atrium"]
    well = BUILDING["escalator_well_2f"]
    sd = BUILDING["service_desk"]
    pr = BUILDING["promo_rack"]
    bz = BUILDING["blind_zone_2f"]
    bf = bz["baffle_wall"]
    ka = BUILDING["kids_zone_arch_2f"]

    if floor == "1F":
        zones = [
            ((-18.0, -14.0), 8.5, 9.5, "#fdebd0", "西南精品服装店\n(走失发生处)"),
            ((10.5, -14.0), 7.5, 11.5, "#e8f6f3", "东南咖啡烘焙店"),
            ((10.5, 2.5), 7.5, 11.5, "#eaf2f8", "东北文创书屋"),
            ((-18.0, 3.5), 7.5, 10.5, "#f4ecf7", "西北生活馆/超市"),
            ((-16.5, -3.5), 6.0, 7.0, "#d6eaf8", "1F 西直梯厅\n(2部直梯)"),
            ((10.5, -2.5), 7.5, 5.0, "#fef9e7", "1F 东通道\n→ 地铁连廊"),
            ((-4.5, -14.0), 9.0, 5.5, "#e9f7ef", "南主入口大厅"),
        ]
        for (x, y), w, h, color, label in zones:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#7f8c8d", lw=1.1))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.0, color="#2c3e50")

        # Atrium open floor
        ax.add_patch(
            Rectangle(
                (at["x0"], at["y0"]),
                at["x1"] - at["x0"],
                at["y1"] - at["y0"],
                facecolor="#ffffff",
                edgecolor="#5d6d7e",
                lw=1.4,
                ls="--",
            )
        )
        ax.text(-0.5, 1.0, "1F 挑空中庭\n(12m × 8m)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#34495e")

        # Unified Service Desk
        ax.add_patch(
            Rectangle(
                (sd["x0"], sd["y0"]),
                sd["x1"] - sd["x0"],
                sd["y1"] - sd["y0"],
                facecolor="#d98880",
                edgecolor="#78281f",
                lw=1.2,
            )
        )
        ax.text((sd["x0"] + sd["x1"]) / 2, (sd["y0"] + sd["y1"]) / 2, "服务台", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#4a235a")

        # Promo rack outside SW boutique
        ax.add_patch(
            Rectangle((pr["x0"], pr["y0"]), pr["x1"] - pr["x0"], pr["y1"] - pr["y0"], facecolor="#d4ac0d", edgecolor="#7d6608", lw=1.0)
        )

        # Shared raw co-visibility zone (M03 & M04)
        ax.add_patch(
            Rectangle((3.2, -2.5), 4.0, 2.5, facecolor="#f9e79f", alpha=0.45, edgecolor="#b7950b", lw=1.2, ls=":")
        )
        ax.text(5.2, 0.35, "M03/M04原片共视", ha="center", va="bottom", fontsize=7.2, color="#7d6608", fontweight="bold")

        # Escalators (1F -> 2F)
        ax.add_patch(Rectangle((6.8, -10.0), 1.2, 9.0, facecolor="#d5dbdb", edgecolor="#2c3e50", lw=1.2))
        ax.text(7.4, -5.5, "上行\n扶梯\n↓2F", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1a5276")
        ax.add_patch(Rectangle((8.4, -10.0), 1.2, 9.0, facecolor="#eaeded", edgecolor="#7f8c8d", lw=1.0))
        ax.text(9.0, -5.5, "下行\n扶梯", ha="center", va="center", fontsize=6.8, color="#566573")

        # South entrance doors
        ax.plot([-2.8, 2.8], [-14.0, -14.0], color="#1e8449", lw=4.5)
        ax.text(0, -14.6, "▲ 南主入口大门", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#1e8449")
    else:
        zones = [
            ((-18.0, -14.0), 7.5, 10.5, "#f2f4f4", "2F 西南区域"),
            ((-10.5, -14.0), 13.5, 4.2, "#fef5e7", "2F 南侧亲子餐饮 / 母婴馆"),
            ((10.5, -14.0), 7.5, 10.0, "#f2f4f4", "2F 东南甜品休闲"),
            ((11.5, 4.0), 6.5, 10.0, "#fdebd0", "奇趣儿童区\n(内部无监控/终点)"),
            ((-18.0, 3.5), 7.5, 10.5, "#f2f4f4", "2F 西北母婴店"),
            ((-16.5, -3.5), 6.0, 7.0, "#d6eaf8", "2F 西直梯厅\n(与1F对齐)"),
            ((-10.5, 8.5), 7.0, 4.5, "#ebf5fb", "2F 卫生间通道"),
            ((bz["x0"], bz["y0"]), bz["x1"] - bz["x0"], 5.5, "#fadbd8", "无监控盲区\n(停留75秒)"),
            ((bz["x1"], 8.5), 8.0, 4.5, "#fef9e7", "2F 北东走廊"),
        ]
        for (x, y), w, h, color, label in zones:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#7f8c8d", lw=1.1))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.8, color="#2c3e50")

        # Atrium void on 2F
        ax.add_patch(
            Rectangle(
                (at["x0"], at["y0"]),
                at["x1"] - at["x0"],
                at["y1"] - at["y0"],
                facecolor="#d6dbdf",
                edgecolor="#34495e",
                lw=1.8,
                hatch="///",
            )
        )
        ax.text(0, 0, "中庭挑空\n(玻璃护栏)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#2c3e50",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor="none"))

        # 2F Escalator Cutout Hole (explicitly open well + guardrails)
        ax.add_patch(
            Rectangle(
                (well["x0"], well["y0"]),
                well["x1"] - well["x0"],
                well["y1"] - well["y0"],
                facecolor="#d4e6f1",
                edgecolor="#1b4f72",
                lw=1.8,
                hatch="xxx",
            )
        )
        ax.text(8.2, -5.5, "2F 扶梯孔\n(开口+护栏)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#154360",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="#1b4f72", lw=0.7))
        ax.text(7.4, -10.3, "▲到达口", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#1a5276")

        # M08 Structural Occlusion Pillar
        p8 = BUILDING["m08_occlusion_pillar"]
        ax.add_patch(
            Rectangle((p8["x0"], p8["y0"]), p8["x1"] - p8["x0"], p8["y1"] - p8["y0"], facecolor="#2c3e50", edgecolor="#1b2631", lw=1.3, zorder=8)
        )
        ax.text((p8["x0"] + p8["x1"]) / 2, p8["y1"] + 0.3, "M08近边遮挡柱", ha="center", va="bottom", fontsize=7.2, color="#922b21", fontweight="bold")

        # Blind-zone Partition Walls & Central Staggered Baffle Wall
        ax.plot([bz["x0"], bz["x0"]], [8.5, 11.0], color="#1b2631", lw=2.8, zorder=7)
        ax.plot([bz["x1"], bz["x1"]], [8.5, 11.0], color="#1b2631", lw=2.8, zorder=7)
        ax.add_patch(Rectangle((bf["x0"] - 0.12, bf["y0"]), 0.24, bf["y1"] - bf["y0"], facecolor="#922b21", edgecolor="#641e16", lw=1.0, zorder=8))
        ax.text(0.0, 14.3, "中置错位隔墙(阻断M10与M12直视)", ha="center", va="bottom", fontsize=7.2, color="#922b21", fontweight="bold")

        # Kids Zone Archway
        ax.plot([ka["x"], ka["x"]], [ka["door_y"][0], ka["door_y"][1]], color="#d35400", lw=4.5, zorder=7)

    # Atrium corner structural columns
    for cx in (at["x0"], at["x1"]):
        for cy in (at["y0"], at["y1"]):
            ax.add_patch(Rectangle((cx - 0.35, cy - 0.35), 0.7, 0.7, facecolor="#566573", edgecolor="#2c3e50", zorder=7))

    ax.set_xlabel("X 东西方向 (米)", fontsize=9)
    ax.set_ylabel("Y 南北方向 (米)", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.35, color="#95a5a6")


def draw_cameras_and_links(ax, floor: str) -> None:
    floor_cams = [c for c in CAMERAS if c["floor"] == floor]
    label_offsets = {
        "m01": (1.8, 0.5),
        "m02": (1.5, -1.2),
        "m03": (1.8, -0.8),
        "m04": (-1.7, -1.0),
        "m05": (0.0, 1.3),
        "m06": (1.3, 1.0),
        "m07": (-1.5, 0.9),
        "m08": (1.4, 0.9),
        "m09": (1.5, -0.8),
        "m10": (0.0, -1.2),
        "m11": (1.3, 1.0),
        "m12": (0.0, -1.2),
    }
    for cam in floor_cams:
        px, py, _ = cam["pos"]
        yaw, _ = camera_yaw_pitch_deg(cam)
        fov = hfov_deg(cam["lens_mm"])
        radius = 6.2 if cam["lens_mm"] <= 23 else 5.5
        wedge = Wedge(
            (px, py),
            radius,
            yaw - fov / 2,
            yaw + fov / 2,
            facecolor="#3498db",
            alpha=0.14,
            edgecolor="#2980b9",
            lw=0.9,
        )
        ax.add_patch(wedge)
        ax.plot(px, py, marker="o", markersize=8.0, color="#1f618d", markeredgecolor="white", markeredgewidth=1.2, zorder=9)
        ox, oy = label_offsets.get(cam["id"], (0.8, 0.8))
        ax.text(
            px + ox,
            py + oy,
            cam["id"].upper(),
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#154360",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#2980b9", alpha=0.92),
            zorder=10,
        )

    # Directed adjacency arrows
    for cam in floor_cams:
        x1, y1, _ = cam["pos"]
        for nid in cam["neighbors"]:
            target = CAMERA_BY_ID[nid]
            if target["floor"] == floor:
                x2, y2, _ = target["pos"]
                arrow = FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    connectionstyle="arc3,rad=0.14",
                    arrowstyle="-|>,head_length=5.5,head_width=3.2",
                    color="#7d3c98",
                    lw=1.2,
                    ls="--",
                    alpha=0.72,
                    zorder=5,
                )
                ax.add_patch(arrow)
            else:
                ax.text(
                    x1 + (1.8 if x1 < 0 else -2.0),
                    y1 + (1.6 if y1 > 0 else -1.6),
                    f"跨层→{nid.upper()}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="#6c3483",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#f5eef8", edgecolor="#8e44ad", lw=0.8),
                    zorder=10,
                )


def draw_routes(ax, floor: str) -> None:
    tp = TRAJECTORIES["target"]
    if floor == "1F":
        # T + G together (00:01 -> 00:10)
        pts_tg = [(x, y) for t, x, y, _ in tp if 1.0 <= t <= 10.0]
        ax.plot([p[0] for p in pts_tg], [p[1] for p in pts_tg], color="#27ae60", lw=2.8, zorder=7, label="T+G 同行 (00:01–00:10)")

        # T alone (00:10 -> 00:37 on escalator)
        pts_t = [(x, y) for t, x, y, _ in tp if 10.0 <= t <= 37.0]
        ax.plot([p[0] for p in pts_t], [p[1] for p in pts_t], color="#e74c3c", lw=2.8, zorder=7, label="走失儿童 T 路线 (1.1–1.4 m/s)")
        for i in (1, 3, 5, 7):
            if i + 1 < len(pts_t):
                ax.annotate("", xy=pts_t[i + 1], xytext=pts_t[i], arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.8), zorder=7)

        # Lost marker at promo rack
        ax.plot(-7.1, -7.8, marker="*", markersize=13, color="#d35400", markeredgecolor="white", zorder=11)
        ax.text(-7.2, -9.2, "10s停/11s分离", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#d35400")

        # Decoy D in M05
        dp = [(x, y) for _, x, y, _ in TRAJECTORIES["decoy"]]
        ax.plot([p[0] for p in dp], [p[1] for p in dp], color="#f39c12", lw=2.8, ls="-.", zorder=7, label="相似衣着干扰 D (M05)")
        ax.annotate("", xy=dp[-2], xytext=dp[1], arrowprops=dict(arrowstyle="-|>", color="#d68910", lw=1.9), zorder=7)
    else:
        # T on 2F before blind zone (00:37 -> 01:11)
        pts_t1 = [(x, y) for t, x, y, _ in tp if 37.0 <= t <= 71.0]
        ax.plot([p[0] for p in pts_t1], [p[1] for p in pts_t1], color="#e74c3c", lw=2.8, zorder=7, label="走失儿童 T 2F路线")
        for i in (1, 3, 5, 8, 10, 11):
            if i + 1 < len(pts_t1):
                ax.annotate("", xy=pts_t1[i + 1], xytext=pts_t1[i], arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.8), zorder=7)

        # Blind zone path directly from TRAJECTORIES["target"] (71s -> 146s, detouring around central baffle wall)
        pts_blind = [(x, y) for t, x, y, _ in tp if 71.0 <= t <= 146.0]
        ax.plot([p[0] for p in pts_blind], [p[1] for p in pts_blind], color="#c0392b", lw=2.4, ls=":", zorder=7, label="盲区绕行/停留 (75秒)")

        # T reappears in M12 (02:26 -> 02:32)
        pts_t2 = [(x, y) for t, x, y, _ in tp if t >= 146.0]
        ax.plot([p[0] for p in pts_t2], [p[1] for p in pts_t2], color="#e74c3c", lw=2.8, zorder=7)
        ax.annotate("", xy=pts_t2[-2], xytext=pts_t2[0], arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.0), zorder=7)

        # Final appearance marker
        ax.plot(11.6, 11.2, marker="X", markersize=11, color="#922b21", markeredgecolor="white", zorder=11)
        ax.text(10.0, 13.7, "最后出现 M12 (02:32)\n触边无邻居终点", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fdedec", edgecolor="#c0392b"))

    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)


def main() -> None:
    out_path = Path(__file__).resolve().parent / "local" / "floorplan_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8.2), dpi=160)
    fig.suptitle(
        "星悦广场儿童走失场景 · 双层俯视平面总图（36m×28m / 12路侧拍视野 / 2F扶梯孔与盲区隔墙 / 真实步速路径）",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    for ax, floor, title in (
        (axes[0], "1F", "1F 平面图（M01–M06：10s停/11s分离、M03/M04原片共视、M04/M05检索并行、上行扶梯14s含盲12s）"),
        (axes[1], "2F", "2F 平面图（M07–M12：2F扶梯孔、M08近边柱遮挡不重现、M09分支、75s隔墙盲区、M12无邻居终点）"),
    ):
        draw_floor_base(ax, floor)
        draw_cameras_and_links(ax, floor)
        draw_routes(ax, floor)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved floorplan overview to {out_path}")


if __name__ == "__main__":
    main()
