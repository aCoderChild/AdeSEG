"""Render the inference pipeline from the confirmed-release PolypGen run."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1]
INK = "#213547"
BLUE = "#165EAA"
GREEN = "#226957"
COLORS = {
    "native": (INK, "#FFFFFF"),
    "learned": (BLUE, "#EAF3FF"),
    "temporal": (GREEN, "#EDF7F4"),
}

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 7.4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 100), ylim=(0, 104))
ax.axis("off")


def panel(y, height, title):
    ax.add_patch(FancyBboxPatch(
        (1, y), 98, height, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor="#F6F8FA", edgecolor="#D4DDE5", linewidth=0.9,
    ))
    ax.text(4, y + height - 2.6, title, color=INK, fontsize=10.5,
            fontweight="bold", va="center")


def box(x, y, width, height, label, style="native"):
    edge, fill = COLORS[style]
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=fill, edgecolor=edge, linewidth=0.95, zorder=3,
    ))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            color=edge, fontsize=8.3, linespacing=1.18, zorder=4)


def arrow(*points, color=INK, dashed=False):
    ax.plot(*zip(*points), color=color, lw=0.85,
            linestyle="--" if dashed else "-", zorder=2)
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], color=color, arrowstyle="-|>", mutation_scale=8,
        linewidth=0.85, shrinkA=0, shrinkB=0, linestyle="--" if dashed else "-",
        zorder=2,
    ))


panel(72, 31, "A   Automatic acquisition")
box(4, 88, 16, 7, "Source frame")
box(25, 88, 20, 7, "Frozen Hiera-B+\nimage encoder")
box(50, 88, 20, 7, "Multiscale FGPI\n32 / 64 / 256 channels", "learned")
box(25, 78, 20, 7, "YOLOv8n box\nAcquisition only")
box(75, 83, 21, 9, "Select one candidate\nand decode one mask")
box(32, 73.5, 32, 5.6, "Freeze seed after confirmation", "temporal")
arrow((20, 91.5), (25, 91.5))
arrow((45, 91.5), (50, 91.5))
arrow((12, 88), (12, 81.5), (25, 81.5))
arrow((70, 91.5), (72.5, 91.5), (72.5, 89.5), (75, 89.5), color=BLUE)
arrow((45, 81.5), (72.5, 81.5), (72.5, 85.5), (75, 85.5))
arrow((85.5, 83), (85.5, 76.3), (64, 76.3), color=GREEN)

panel(7, 61, "B   Causal propagation and memory writeback")
box(5, 54, 20, 8, "Current frame")
box(5, 43, 20, 8, "Frozen Hiera-B+\nimage encoder")
box(40, 54, 26, 8, "Native memory attention\nand mask decode")
box(73, 54, 21, 8, "Retained memory\nfrom earlier frames", "temporal")
box(5, 30, 20, 9, "Multiscale FGPI\nForeground / background\npoints", "learned")
box(33, 30, 31, 9, "Native prompt encoder and decoder\nMemory-conditioned and image-only\npoint candidates")
box(72, 30, 22, 9, "Learned reliability\nNative, prompted, or empty", "learned")
box(65, 17, 29, 8, "Selected mask, presence, pointer", "temporal")
box(30, 17, 26, 8, "Native memory encoder\nWrite this frame", "temporal")
box(57, 8.5, 37, 5, "Save selected mask")
arrow((48, 73.5), (48, 70), (83.5, 70), (83.5, 62), color=GREEN)
ax.text(68, 70.8, "Replay frozen seed", ha="center", fontsize=7.5, color=GREEN)
arrow((15, 54), (15, 51))
arrow((25, 47), (34, 47), (34, 58), (40, 58))
arrow((73, 58), (66, 58), color=GREEN)
arrow((15, 43), (15, 39), color=BLUE)
arrow((25, 34.5), (33, 34.5), color=BLUE)
arrow((34, 47), (42, 47), (42, 39))
arrow((53, 54), (53, 39))
arrow((66, 55.5), (70, 55.5), (70, 41.5), (83, 41.5), (83, 39))
arrow((64, 34.5), (72, 34.5), color=BLUE)
arrow((81, 30), (81, 25), color=GREEN)
arrow((65, 21), (56, 21), color=GREEN)
arrow((81, 17), (81, 13.5))
arrow((5, 47), (3.5, 47), (3.5, 23), (30, 23), color=GREEN)
arrow((43, 17), (43, 15.2), (97, 15.2), (97, 58), (94, 58),
      color=GREEN, dashed=True)
ax.text(7, 9.3, "Dashed arrow shows the memory read on the next frame.",
        fontsize=7.4, color=GREEN)
ax.text(3, 3.1, "Reference masks enter offline scoring. Predictions before seed availability are scored as empty.",
        fontsize=7.9, color=INK)

for extension in ("pdf", "png"):
    fig.savefig(OUT / f"architecture_polypgen_learned.{extension}", dpi=300, facecolor="white")
plt.close(fig)
