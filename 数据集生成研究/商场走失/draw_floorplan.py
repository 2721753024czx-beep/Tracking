"""Draw a high-resolution 2-floor top-down overview map for the shopping mall
missing-child scenario (`商场走失`), directly reading geometry, camera FOV cones,
directed adjacency arrows, and target/decoy paths from `scenes.py`.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle, Wedge

from scenes import BUILDING, CAMERA_BY_ID, CAMERAS, camera_yaw_pitch_deg, hfov_deg

# Prefer Chinese-capable fonts available on macOS.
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
    ax.set_xlim(-25.5, 25.5)
    ax.set_ylim(-19.5, 19.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7f8fa")

    # Outer shell
    ax.add_patch(Rectangle((-24, -18), 48, 36, facecolor="#eef1f5", edgecolor="#2b3440", lw=2.2))

    # Shops & functional zones
    if floor == "1F":
        zones = [
            ((-24, -18), 10, 12, "#fdebd0", "西南精品服装店\n(走失发生处)"),
            ((14, -18), 10, 14, "#e8f6f3", "东南咖啡/烘焙店"),
            ((14, 4), 10, 14, "#eaf2f8", "东北文创书屋"),
            ((-24, 5), 10, 13, "#f4ecf7", "西北精品超市入口"),
            ((-22, -4), 8, 8, "#d6eaf8", "1F 西直梯厅\n(2部直梯)"),
            ((14, -3), 10, 6, "#fef9e7", "1F 东通道\n→ 地铁连廊(无监控)"),
            ((-5, -18), 10, 7, "#e9f7ef", "南主入口大厅"),
            ((5.0, -5.2), 3.2, 2.2, "#fadbd8", "服务台\n(报警处)"),
        ]
        for (x, y), w, h, color, label in zones:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#7f8c8d", lw=1.1))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, color="#2c3e50")

        # Atrium (1F open floor)
        at = BUILDING["atrium"]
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
        ax.text(0, 0.5, "1F 挑空中庭\n(18m × 12m)", ha="center", va="center", fontsize=10, fontweight="bold", color="#34495e")

        # Shared FOV overlap platform highlight (M03 & M04)
        ax.add_patch(
            Rectangle((6.2, -3.2), 5.6, 4.6, facecolor="#f9e79f", alpha=0.45, edgecolor="#d4ac0d", lw=1.2, ls=":")
        )
        ax.text(9.0, 2.0, "M03/M04 共视区", ha="center", va="bottom", fontsize=7.5, color="#9a7d0a", fontweight="bold")

        # Escalators (1F -> 2F)
        ax.add_patch(Rectangle((9.9, -11.5), 1.2, 10.0, facecolor="#d5dbdb", edgecolor="#2c3e50", lw=1.2))
        ax.text(10.5, -6.5, "上行\n扶梯\n↓2F", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1a5276")
        ax.add_patch(Rectangle((11.5, -11.5), 1.2, 10.0, facecolor="#eaeded", edgecolor="#7f8c8d", lw=1.0))
        ax.text(12.1, -6.5, "下行\n扶梯", ha="center", va="center", fontsize=7, color="#566573")

        # South entrance doors
        ax.plot([-2.5, 2.5], [-18, -18], color="#1e8449", lw=4.5)
        ax.text(0, -18.8, "▲ 南主入口大门", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#1e8449")
    else:
        zones = [
            ((-24, -18), 10, 12, "#f2f4f4", "2F 西南亲子餐饮"),
            ((14, -18), 10, 14, "#f2f4f4", "2F 东南甜品/休闲"),
            ((15, 6), 9, 12, "#fdebd0", "奇趣儿童游乐区\n(内部无监控/终点)"),
            ((-24, 5), 10, 13, "#f2f4f4", "2F 西北母婴店"),
            ((-22, -4), 8, 8, "#d6eaf8", "2F 西直梯厅\n(与1F对齐)"),
            ((-14, 11), 9, 5, "#ebf5fb", "卫生间通道"),
            ((-5, 11), 7, 7, "#fadbd8", "无监控盲区\n(卫生间/休息连廊\n停留75秒)"),
            ((2, 11), 13, 5, "#fef9e7", "2F 北东走廊"),
        ]
        for (x, y), w, h, color, label in zones:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#7f8c8d", lw=1.1))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, color="#2c3e50")

        # Atrium void on 2F
        at = BUILDING["atrium"]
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
        ax.text(0, 0, "中庭挑空\n(玻璃护栏)", ha="center", va="center", fontsize=10, fontweight="bold", color="#2c3e50",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))

        # Escalator arrival on 2F
        ax.add_patch(Rectangle((9.9, -11.5), 1.2, 10.0, facecolor="#d5dbdb", edgecolor="#2c3e50", lw=1.2))
        ax.text(10.5, -10.0, "上行\n到达口", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1a5276")
        ax.add_patch(Rectangle((11.5, -11.5), 1.2, 10.0, facecolor="#eaeded", edgecolor="#7f8c8d", lw=1.0))

        # Structural pillar in 2F south corridor (occlusion test at M08)
        ax.add_patch(Rectangle((-1.4, -7.6), 0.8, 0.8, facecolor="#34495e", edgecolor="#1b2631", lw=1.2))
        ax.text(-1.0, -6.5, "遮挡立柱", ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")

        # Archway to kids zone
        ax.plot([15, 15], [12.0, 15.0], color="#d35400", lw=4.5)

    # Structural columns at atrium corners
    for cx in (-9.0, 9.0):
        for cy in (-6.0, 6.0):
            ax.add_patch(Rectangle((cx - 0.35, cy - 0.35), 0.7, 0.7, facecolor="#566573", edgecolor="#2c3e50"))

    ax.set_xlabel("X 东西方向 (米)", fontsize=9)
    ax.set_ylabel("Y 南北方向 (米)", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.35, color="#95a5a6")


def draw_cameras_and_links(ax, floor: str) -> None:
    floor_cams = [c for c in CAMERAS if c["floor"] == floor]
    for cam in floor_cams:
        px, py, _ = cam["pos"]
        yaw, _ = camera_yaw_pitch_deg(cam)
        fov = hfov_deg(cam["lens_mm"])
        radius = 8.5 if cam["lens_mm"] <= 20 else 7.5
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

        # Camera icon
        ax.plot(px, py, marker="o", markersize=8.5, color="#1f618d", markeredgecolor="white", markeredgewidth=1.2, zorder=6)
        # Label offset to avoid clutter
        label_offsets = {
            "m01": (2.2, 0.6),
            "m02": (-1.5, -1.6),
            "m03": (-1.8, -1.4),
            "m04": (1.8, 1.0),
            "m05": (0.0, 1.3),
            "m06": (1.5, 1.2),
            "m07": (1.6, -1.4),
            "m08": (0.0, 1.1),
            "m09": (1.8, -1.2),
            "m10": (-1.0, -1.5),
            "m11": (1.5, 1.2),
            "m12": (0.0, -1.6),
        }
        ox, oy = label_offsets.get(cam["id"], (0.8, 0.8))
        ax.text(
            px + ox,
            py + oy,
            cam["id"].upper(),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#154360",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#2980b9", alpha=0.92),
            zorder=7,
        )

    # Directed adjacency arrows within same floor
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
                    arrowstyle="-|>,head_length=6,head_width=3.5",
                    color="#7d3c98",
                    lw=1.3,
                    ls="--",
                    alpha=0.75,
                    zorder=5,
                )
                ax.add_patch(arrow)
            else:
                # Cross-floor badge near camera
                ax.text(
                    x1,
                    y1 - 2.4 if y1 > 0 else y1 + 2.4,
                    f"跨层→{nid.upper()}",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color="#6c3483",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#f5eef8", edgecolor="#8e44ad", lw=0.8),
                    zorder=8,
                )


def draw_routes(ax, floor: str) -> None:
    if floor == "1F":
        # T + G together (M01 -> M02)
        pts_tg = [(0.0, -17.5), (-1.5, -12.5), (-9.5, -8.5)]
        ax.plot([p[0] for p in pts_tg], [p[1] for p in pts_tg], color="#27ae60", lw=2.8, zorder=6, label="T+G 同行 (00:01–00:10)")
        # T alone (M02 -> M03 -> M04 -> escalator)
        pts_t = [(-9.5, -8.5), (-3.0, -6.2), (3.5, -2.5), (9.5, -1.2), (10.5, -2.0), (10.5, -10.5)]
        ax.plot([p[0] for p in pts_t], [p[1] for p in pts_t], color="#e74c3c", lw=3.0, zorder=6, label="走失儿童 T 路线")
        for i in range(len(pts_t) - 1):
            ax.annotate(
                "",
                xy=pts_t[i + 1],
                xytext=pts_t[i],
                arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.0),
                zorder=6,
            )
        # Lost marker
        ax.plot(-9.5, -8.5, marker="*", markersize=14, color="#d35400", markeredgecolor="white", zorder=9)
        ax.text(-9.5, -10.3, "走失点 00:11", ha="center", va="top", fontsize=8, fontweight="bold", color="#d35400")

        # Decoy D in M05
        pts_d = [(15.2, 0.0), (23.0, 0.0)]
        ax.plot([p[0] for p in pts_d], [p[1] for p in pts_d], color="#f39c12", lw=2.8, ls="-.", zorder=6, label="相似衣着干扰 D (M05)")
        ax.annotate("", xy=pts_d[1], xytext=pts_d[0], arrowprops=dict(arrowstyle="-|>", color="#d68910", lw=2.0), zorder=6)
    else:
        # T on 2F: M07 -> M08 -> M09 -> M10
        pts_t1 = [(10.5, -11.5), (7.0, -9.2), (2.0, -8.8), (-1.0, -8.8), (-7.0, -8.8), (-11.5, -5.0), (-11.5, 6.0), (-11.5, 13.0), (-5.5, 14.0)]
        ax.plot([p[0] for p in pts_t1], [p[1] for p in pts_t1], color="#e74c3c", lw=3.0, zorder=6, label="走失儿童 T 可见路线")
        for idx in (1, 3, 5, 7):
            ax.annotate("", xy=pts_t1[idx + 1], xytext=pts_t1[idx], arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.0), zorder=6)

        # Blind zone dotted path (75s gap)
        pts_blind = [(-5.5, 14.0), (-1.5, 15.0), (3.5, 13.8)]
        ax.plot([p[0] for p in pts_blind], [p[1] for p in pts_blind], color="#c0392b", lw=2.4, ls=":", zorder=6, label="盲区停留/穿行 (75秒)")

        # T reappears in M12 and enters kids zone
        pts_t2 = [(3.5, 13.8), (14.8, 13.8)]
        ax.plot([p[0] for p in pts_t2], [p[1] for p in pts_t2], color="#e74c3c", lw=3.0, zorder=6)
        ax.annotate("", xy=pts_t2[1], xytext=pts_t2[0], arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.2), zorder=6)

        # Final appearance marker
        ax.plot(14.6, 13.8, marker="X", markersize=12, color="#922b21", markeredgecolor="white", zorder=9)
        ax.text(11.5, 16.5, "最后出现 M12 (02:20)\n触边无邻居终点", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#922b21",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#fdedec", edgecolor="#c0392b"))

    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)


def main() -> None:
    out_path = Path(__file__).resolve().parent / "local" / "floorplan_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8.2), dpi=160)
    fig.suptitle(
        "星悦广场儿童走失场景 · 双层俯视平面总图（12路摄像头视野 / 有向邻接 / 走失与干扰路线）",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    for ax, floor, title in (
        (axes[0], "1F", "1F 平面图（M01–M06：入场、走失现场、M03/M04共视、M05相似衣着、上行扶梯）"),
        (axes[1], "2F", "2F 平面图（M07–M12：扶梯到达、M08遮挡、M09分支、75秒盲区、M12无邻居终点）"),
    ):
        draw_floor_base(ax, floor)
        draw_cameras_and_links(ax, floor)
        draw_routes(ax, floor)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved floorplan overview to {out_path}")


if __name__ == "__main__":
    main()
