"""Render the methodology figure for PolypGen run he5vvpuo.

Figures4papers and Lean-SAM2 Figure 1 informed the layout. The image crops
and mask overlays are from the run. Point, box and token drawings are schematic.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path as PlotPath


OUT = Path(__file__).resolve().parents[1]
INK = "#192838"
FLOW = "#495D70"
POINT = "#195BB4"
UPDATE = "#724788"
RECOVERY = "#9B591B"
MEMORY = "#176C60"
BLUE_BG = "#EBF4FF"
VIOLET_BG = "#F6EFF9"
GREEN_BG = "#ECF6F2"

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(6.4, 7.2))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 160), ylim=(0, 180))
ax.axis("off")
examples = plt.imread(OUT / "architecture_examples.png")
crop_width = examples.shape[1] // 4
crops = [examples[:, i * crop_width : (i + 1) * crop_width] for i in range(4)]


def label(x, y, value, size=8, *, color=INK, bold=False, align="center"):
    ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
            weight="bold" if bold else "normal", linespacing=1.11, zorder=6)


def block(x, y, w, h, name="", *, edge=FLOW, fill="white", size=8, layer=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.05",
        facecolor=fill, edgecolor=edge, linewidth=0.85, zorder=layer,
    ))
    if name:
        label(x + w / 2, y + h / 2, name, size, color=edge, bold=True)


def panel(y, h, letter, name):
    block(1, y, 158, h, edge="#CBD6E1", fill="#FAFCFE", layer=0)
    label(5, y + h - 4.7, letter, 10.5, bold=True, align="left")
    label(11, y + h - 4.7, name, 10.5, bold=True, align="left")


def arrow(*vertices, color=FLOW, dashed=False):
    ax.add_patch(FancyArrowPatch(
        path=PlotPath(vertices), arrowstyle="-|>", mutation_scale=8.6,
        linewidth=1.05, linestyle=(0, (3, 2)) if dashed else "-",
        color=color, capstyle="round", joinstyle="round", zorder=4,
    ))


def tile(x, y, w, h, fill, edge, linewidth=0.55, layer=3):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                           linewidth=linewidth, zorder=layer))


def grid(x, y, w, h, columns, rows, color, fill, active=None):
    for row in range(rows):
        for col in range(columns):
            chosen = active is None or (col, row) in active
            tile(x + w * col / columns, y + h * row / rows,
                 w / columns, h / rows, fill if chosen else "#F3F7F8",
                 color if chosen else "#D6E3E7", linewidth=0.43)


def pyramid(x, y):
    grid(x, y + 6, 11, 3, 7, 2, POINT, "#E0ECFA")
    grid(x + 1.1, y + 2.8, 8.8, 3, 5, 2, POINT, "#D3E5F8")
    grid(x + 2.1, y - .4, 6.8, 3, 3, 2, POINT, "#BED9F5")


def photo(x, y, w, crop, *, annotation=""):
    h = w * crops[crop].shape[0] / crops[crop].shape[1]
    ax.imshow(crops[crop], extent=(x, x + w, y, y + h), aspect="auto", zorder=3)
    tile(x, y, w, h, "none", FLOW, layer=4)
    if annotation in {"box", "both"}:
        tile(x + .27 * w, y + .24 * h, .44 * w, .61 * h,
             "none", "#FFE37B", linewidth=0.85, layer=5)
    if annotation in {"points", "both"}:
        for dx, dy, marker, color in ((.48, .56, "+", "#A9F4CE"), (.18, .25, "_", "#FFD0D0")):
            px, py = x + dx * w, y + dy * h
            ax.scatter(px, py, s=15, c="#213040", edgecolors="white", linewidths=.4, zorder=5)
            ax.scatter(px, py, s=6, c=color, marker=marker, linewidths=.75, zorder=6)


def memory_cards(x, y):
    grid(x, y, 5.4, 4.6, 2, 2, MEMORY, "#CFE8DE")
    grid(x + 7.2, y, 5.4, 4.6, 2, 2, MEMORY, "#B1DCCA")
    grid(x + 14.4, y, 7.1, 4.6, 4, 3, MEMORY, "#91CCB7")


# A. The point and box routes meet only when the prompt variants are formed.
panel(133, 45.5, "A", "Automatic target acquisition")
photo(5, 146.5, 16, 0)
label(13, 144, "Source frame")
block(28, 154.5, 18, 9, "Hiera + FPN", size=7.2)
block(28, 139, 18, 9, "YOLO", edge=RECOVERY, fill="#FFF3E6")
block(53, 153.5, 34, 11, "Context-Aware\nPoint Generation",
      edge=POINT, fill=BLUE_BG, size=8.4)
block(92, 138, 17, 26, edge="#BDCBD8", fill="#F1F5F9")
for y, annotation in [(156, "points"), (148, "box"), (140, "both")]:
    photo(95.5, y, 10, 0, annotation=annotation)
block(114, 145.5, 22, 12, "SAM 2.1\nmask decoder", size=7.5)
label(125, 141.6, "Rank and confirm", 7)
photo(141, 148.0, 14.5, 1)
block(138.5, 135.25, 19.5, 7, "Mask replay", edge=MEMORY, fill=GREEN_BG, size=7.1)
arrow((148.25, 148), (148.25, 142.25), color=MEMORY)
arrow((21, 152.5), (24, 152.5), (24, 159), (28, 159))
arrow((24, 152.5), (24, 143.5), (28, 143.5), color=RECOVERY)
arrow((46, 159), (53, 159), color=POINT)
arrow((46, 143.5), (92, 143.5), color=RECOVERY)
arrow((87, 159), (92, 159), color=POINT)
arrow((37, 163.5), (37, 166.9), (125, 166.9), (125, 157.5))
arrow((109, 151.5), (114, 151.5))
arrow((136, 153.4), (141, 153.4))

# B. Propagation stays on the main row. The dashed branch supplies recovery.
panel(77, 54, "B", "Causal mask propagation")
photo(5, 98, 16, 2)
label(13, 95.2, r"Frame $t$")
block(27, 98.5, 18, 10.5, "Hiera\n+ FPN", size=6.95)
pyramid(49, 99.2)
block(65, 98.5, 20, 10.5, "Memory\nattention")
block(91, 98.5, 19, 10.5, "Native\ndecoder")
block(117, 98.5, 18, 10.5, "Select\nprediction", size=7.5)
photo(141, 98.3, 14.5, 3)
label(148.25, 95.4, "Output mask")
block(63, 113.5, 24, 8.5, edge="#A4C8BE", fill=GREEN_BG)
memory_cards(64.2, 115.5)
label(90, 117.85, "Memory from earlier frames", color=MEMORY, align="left")
arrow((75, 113.5), (75, 109), color=MEMORY)
for start, end in [(21, 27), (45, 49), (60, 65), (85, 91), (110, 117), (135, 141)]:
    arrow((start, 103.75), (end, 103.75))

block(63, 80.5, 30, 10.5, "Context-Aware\nPoint Generation",
      edge=POINT, fill=BLUE_BG, size=8)
photo(98, 82, 9, 2, annotation="points")
block(112, 80.5, 23, 10.5, "Guarded\nrecovery", edge=RECOVERY, fill="#FFF3E6")
arrow((54.5, 98.8), (54.5, 85.75), (63, 85.75), color=POINT)
arrow((93, 85.75), (98, 85.75), color=POINT)
arrow((107, 85.75), (112, 85.75), color=RECOVERY, dashed=True)
arrow((100.5, 98.5), (100.5, 94.4), (118, 94.4), (118, 91),
      color=RECOVERY, dashed=True)
arrow((128.5, 91), (128.5, 98.5), color=RECOVERY, dashed=True)

# C. The newest write enters the bank at full resolution. Older entries take
# the separate pruning and condensation path.
panel(1.5, 71.5, "C", "Memory update and retention")
pyramid(7.5, 50.4)
label(5.2, 62.1, "Three FPN levels", 7.7, color=POINT, align="left")
photo(6.5, 37, 13, 3)
label(13, 34.4, r"Selected $\widehat Z_t, z_t$", 7.3)
block(30, 40, 19, 10, "Memory\nencoder")
arrow((19.5, 44), (30, 44))
arrow((15.6, 51.5), (24, 51.5), (24, 48), (30, 48), color=POINT)

block(55, 34, 59, 29, edge=UPDATE, fill=VIOLET_BG, layer=2)
label(84.5, 59.9, "Context-Aware Feature Enrichment", 9, color=UPDATE, bold=True)
arrow((18.5, 56.1), (53, 56.1), (53, 52), (59, 52), color=POINT)
for x in (59, 64, 69):
    grid(x, 49.4, 4, 5.2, 3, 4, POINT, "#D9E9FC")
label(66, 56.2, "Aligned features", 7.25, color=POINT)
arrow((73, 52), (90, 52), color=UPDATE)
grid(90, 48.5, 10, 7, 5, 4, UPDATE, "#D2A5DC",
     {(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)})
label(105.8, 55.5, r"$S_t, P_t$", 7.1, color=UPDATE)
arrow((105.8, 53.8), (100, 52.65), color=UPDATE)
label(102.5, 48.5, r"$\Delta M_t$", 7.2, color=UPDATE, align="left")
arrow((49, 44.9), (51.5, 44.9), (51.5, 39.8), (59, 39.8), color=UPDATE)
grid(59, 36.3, 9, 7, 5, 4, MEMORY, "#BBE0D3")
label(71, 39.8, r"$M_t$", 8, color=UPDATE, align="left")
arrow((76, 39.8), (101, 39.8), color=UPDATE)
arrow((79, 39.8), (79, 47.1), (86.5, 47.1), (86.5, 49.4), (90, 49.4), color=UPDATE)
arrow((95, 48.5), (95, 45.1), (104.75, 45.1), (104.75, 42.7), color=UPDATE)
ax.scatter(104.75, 39.8, s=94, facecolors="white", edgecolors=UPDATE, linewidths=0.85, zorder=5)
label(104.75, 39.8, "+", 10, color=UPDATE, bold=True)
arrow((108.5, 39.8), (128, 39.8), color=UPDATE)
grid(128, 35.8, 15, 8, 6, 5, MEMORY, "#A5D8C5")
label(135.5, 46.6, r"Latest write $\widetilde M_t$", 8, color=MEMORY)

block(4, 5, 152, 24, edge="#A4C8BE", fill=GREEN_BG, layer=2)
grid(8, 13.4, 12, 8, 6, 4, MEMORY, "#C9E7DB")
label(14, 9.6, "Aging entry", 7.6, color=MEMORY)
arrow((20, 17.4), (29, 17.4), color=MEMORY)
label(43, 25.1, "TAMP", 8.6, color=MEMORY, bold=True)
grid(29, 13.4, 12, 8, 6, 4, MEMORY, "#9BCFBA", {(1, 1), (2, 2), (3, 2)})
arrow((41, 17.4), (47, 17.4), color=MEMORY)
for x in (47, 50.7, 54.4):
    tile(x, 15.7, 3, 3.4, "#A6D8C4", MEMORY)
label(43, 9.6, "Retained tokens", 7.6, color=MEMORY)

label(87.5, 25.1, "TCIM", 8.6, color=MEMORY, bold=True)
arrow((57.4, 17.4), (63, 17.4), (63, 18.8), (68, 18.8), color=MEMORY)
arrow((63, 17.4), (63, 10.5), (68, 10.5), color=MEMORY)
for x, color in [(68, "#D9EEE6"), (74.1, "#B8DECF"), (80.2, "#95CFB9")]:
    grid(x, 16.8, 4.7, 4.0, 2, 2, MEMORY, color)
    tile(x, 8.5, 4.7, 4.0, "#FFF1CF", "#96742F")
label(87.5, 18.8, "Working queue", 7.6, color=MEMORY, align="left")
label(87.5, 10.5, "Insurance bank", 7.6, color=MEMORY, align="left")
arrow((114, 18.8), (118, 18.8), (118, 16.1), (122, 16.1), color=MEMORY)
arrow((114, 10.5), (119, 10.5), (119, 13.35), (122, 13.35), color=MEMORY)
block(122, 9.5, 32, 13, edge=MEMORY, fill="white")
memory_cards(126.2, 12)
label(138, 19.4, r"Memory for $t+1$", 7.5, color=MEMORY, bold=True)
arrow((143, 39.8), (148.5, 39.8), (148.5, 22.5), color=MEMORY)

for extension in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"architecture_illustrated.{extension}", dpi=300, facecolor="white")
