"""Render the AdeSEG overview and its three module diagrams."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as PlotPath


FIGURES = Path(__file__).resolve().parents[1]
INK = "#182D3C"
FLOW = "#4D6271"
BORDER = "#B8C8D3"
CAPG = "#175F94"
CAFE = "#23634D"
BANK = "#654280"
CAPG_BG = "#EDF5FC"
CAFE_BG = "#ECF6F0"
BANK_BG = "#F5EFF9"

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(160 / 25.4, 194 / 25.4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 160), ylim=(-48, 146))
ax.axis("off")

examples = plt.imread(FIGURES / "architecture_examples.png")
crop_width = examples.shape[1] // 4


def text(x, y, value, size=8.5, *, color=INK, bold=False, align="center"):
    ax.text(x, y, value, fontsize=size, color=color, ha=align, va="center",
            weight="bold" if bold else "normal", linespacing=1.15, zorder=6)


def box(x, y, width, height, value="", *, edge=BORDER, fill="white", size=9, radius=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        edgecolor=edge, facecolor=fill, linewidth=0.8, zorder=2,
    ))
    if value:
        text(x + width / 2, y + height / 2, value, size, color=INK, bold=True)


def arrow(*points, color=FLOW, dashed=False, width=0.95):
    ax.add_patch(FancyArrowPatch(
        path=PlotPath(points), arrowstyle="-|>", color=color, linewidth=width,
        linestyle=(0, (3, 2)) if dashed else "solid", mutation_scale=8,
        capstyle="round", joinstyle="round", zorder=4,
    ))


def crop(x, y, width, index):
    pixels = examples[:, index * crop_width:(index + 1) * crop_width]
    height = width * pixels.shape[0] / pixels.shape[1]
    ax.imshow(pixels, extent=(x, x + width, y, y + height), aspect="auto", zorder=3)
    return height


def card(x, heading, subtitle, color, fill, full_name):
    box(x, -46, 49, 98, edge=color, fill=fill, radius=3)
    text(x + 4, 47.0, heading, 10.5, color=color, bold=True, align="left")
    # Keep the expanded module names legible at thesis print size.  The card
    # width leaves enough room for both names at this larger size.
    full_multiline = "\n" in full_name
    text(x + 4, 42.8 if full_multiline else 43.5, full_name, 6.6,
         color=color, align="left")
    multiline = "\n" in subtitle
    subtitle_y = 40.8 if full_multiline else (40.1 if multiline else 40.0)
    text(x + 4, subtitle_y, subtitle,
         6.2 if multiline else 6.2, color=color, align="left")


def phase_bracket(left, right, y, label, color=FLOW):
    """Draw a compact phase bracket above the top pipeline."""
    ax.plot((left, right), (y, y), color=color, linewidth=0.8, zorder=3)
    ax.plot((left, left), (y, y - 2.3), color=color, linewidth=0.8, zorder=3)
    ax.plot((right, right), (y, y - 2.3), color=color, linewidth=0.8, zorder=3)
    text((left + right) / 2, y + 2.0, label, 7.0, color=color, bold=True)


def legend_item(x, y, label, color, *, dashed=False, swatch=False):
    if swatch:
        ax.add_patch(Rectangle((x, y - 1.1), 2.2, 2.2, facecolor=color,
                               edgecolor=color, linewidth=0.4, zorder=3))
    else:
        ax.plot((x, x + 2.2), (y, y), color=color, linewidth=1.15,
                linestyle=(0, (3, 2)) if dashed else "solid", zorder=3)
        ax.plot((x + 2.2, x + 2.7), (y, y), color=color, linewidth=1.15, zorder=3)
    text(x + 3.4, y, label, 5.35, color=INK, align="left")


def tile(x, y, width, height, fill, edge):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill,
                           edgecolor=edge, linewidth=0.6, zorder=3))


def feature_space(x, bottom, title, channels, sizes, fills, color):
    box(x, bottom, 41, 23, edge=color)
    text(x + 20.5, bottom + 18.5, title, 8.2, color=color, bold=True)
    for offset, channel, side, fill in zip((7.5, 20.5, 33.5), channels, sizes, fills):
        center = x + offset
        left, lower = center - side / 2, bottom + 9.2 - side / 2
        tile(left, lower, side, side, fill, color)
        for fraction in (1 / 3, 2 / 3):
            dx = fraction * side
            ax.hlines(lower + dx, left, left + side, color=color, linewidth=0.32, zorder=3)
            ax.vlines(left + dx, lower, lower + side, color=color, linewidth=0.32, zorder=3)
        text(center, bottom + 3.2, str(channel), 8.1, color=color, bold=True)


# Target setup feeds separate YOLO and CAPG candidates to the prompt encoder.
box(2, 56, 156, 88, edge="#D5E0E8", fill="#F8FAFC", radius=3)
phase_bracket(3, 101, 133.6, r"Initialization frame $t_0$", CAPG)
phase_bracket(79, 157, 129.0, r"Later frames $t>t_0$", FLOW)
box(3, 114, 20, 12, "YOLO box", edge=CAPG, fill=CAPG_BG, size=8.5)
box(27, 114, 22, 12, "A · CAPG\npoints", edge=CAPG, fill=CAPG_BG, size=8.7)
box(79, 114, 22, 12, "Prompt\nencoder", edge=CAPG, fill=CAPG_BG, size=7.6)
arrow((13, 110), (13, 114), color=CAPG)
arrow((38, 110), (38, 114), color=CAPG)
# Route the detector branch through the clear gap above the boxes.  Its
# horizontal segment stays below the phase bracket and above the labels.
arrow((13, 126), (13, 127.4), (90, 127.4), (90, 126), color=CAPG)
arrow((49, 120), (79, 120), color=CAPG)
arrow((90, 114), (90, 110), color=CAPG)

# Current-frame features travel left to right through propagation.
box(3, 91, 20, 19)
crop(6, 97.4, 14, 2)
text(13, 94, "Frame", 8.6, bold=True)
box(27, 91, 22, 19, "Image\nencoder")
box(54, 91, 20, 19, "B · CAFE\nupdate", edge=CAFE, fill=CAFE_BG)
box(79, 91, 24, 19, "Memory\nattention")
box(108, 91, 19, 19, "Mask\ndecoder")
box(134, 91, 23, 19)
crop(138.5, 97.4, 14, 3)
text(145.5, 94, "Output mask", 7.8, bold=True)
for left, right in ((23, 27), (49, 54), (74, 79), (103, 108), (127, 134)):
    arrow((left, 100.5), (right, 100.5), width=1.45)

# Enriched features and the tracking mask feed the native memory encoder.
box(52, 65, 24, 14, "Memory\nencoder", edge=CAFE, size=8.7)
box(80, 65, 22, 14, "C · Memory\nbank", edge=BANK, fill=BANK_BG, size=8.4)
arrow((64, 91), (64, 79), color=CAFE)
text(61.5, 85, "Enriched features", 8.1, color=CAFE, align="right")
# Route the tracking-mask connection from the mask decoder around the lower
# modules.  The horizontal segment stays in the clear gap above the memory
# encoder and enters it from the left, avoiding the legend and memory bank.
arrow((117.5, 91), (117.5, 84), (48, 84), (48, 72), (52, 72), color=FLOW)
ax.scatter(117.5, 91, s=7, color=FLOW, zorder=5)
text(102, 88.5, "Tracking mask", 8.1, color=FLOW, align="left")
arrow((76, 72), (80, 72), color=BANK)
arrow((91, 79), (91, 91), color=BANK, dashed=True)
text(94, 81.2, "History for later frames", 8.1, color=BANK, align="left")

# Visual legend for the flow and module colors.
legend_item(5, 59.2, "solid flow", FLOW)
legend_item(31, 59.2, "memory feedback", BANK, dashed=True)
legend_item(63, 59.2, "frozen backbone", CAPG, swatch=True)
legend_item(95, 59.2, "prompt generation", "#D8892B", swatch=True)
legend_item(129, 59.2, "CAFE", CAFE, swatch=True)
legend_item(148, 59.2, "retention", BANK, swatch=True)

# A/B-specific helpers. The overview and panel C remain unchanged.
def ab_card(x, heading, full_name, color, fill):
    box(x, -46, 49, 98, edge=color, fill=fill, radius=3)
    text(x + 4, 47.0, heading, 10.5, color=color, bold=True, align="left")
    text(x + 4, 41.8, full_name, 6.2, color=color, align="left")


def ab_features(x, bottom, title, channels, sizes, fills, color):
    box(x, bottom, 41, 21, edge=color)
    # Keep the descriptive label inside the feature-space card at the
    # publication width.  The longer labels otherwise run into the rounded
    # border when the full figure is reduced in the thesis.
    text(x + 20.5, bottom + 17.8, title, 6.2, color=color, bold=True)
    for offset, channel, side, fill in zip((7.5, 20.5, 33.5), channels, sizes, fills):
        center = x + offset
        left, lower = center - side / 2, bottom + 9.2 - side / 2
        tile(left, lower, side, side, fill, color)
        for fraction in (1 / 3, 2 / 3):
            d = fraction * side
            ax.hlines(lower + d, left, left + side, color=color, linewidth=0.32, zorder=3)
            ax.vlines(left + d, lower, lower + side, color=color, linewidth=0.32, zorder=3)
        text(center, bottom + 2.8, f"C={channel}", 6.5, color=color, bold=True)


# A. Schematic heatmaps and point markers share crop coordinates.
ab_card(2, "A · CAPG", "Context-aware point generation", CAPG, CAPG_BG)
native_widths = (32, 64, 256)
native_sizes = (7.5, 6.5, 5.5)
ab_features(6, 16, "Hierarchical encoder features", native_widths, native_sizes,
            ("#C5E5FC", "#C9DBF7", "#DFD4F6"), CAPG)
arrow((26.5, 16), (26.5, 13), color=CAPG)
box(7, 6, 39, 7, "Align + 1×1 convolution", edge=CAPG, size=7.4)
arrow((26.5, 6), (26.5, 3), color=CAPG)
box(7, -4, 39, 7, "CNN prediction head", edge=CAPG, size=7.5)
arrow((26.5, -4), (26.5, -7), color=CAPG)
box(6, -23, 41, 16, edge=CAPG)
foreground = ((0.43, 0.48), (0.58, 0.57))
background = ((0.25, 0.68), (0.77, 0.30))
u, v = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 48))
for center, points, cmap, label in (
    (16.5, foreground, "Blues", "FG heatmap"),
    (36.5, background, "Purples", "BG heatmap"),
):
    heatmap = sum(np.exp(-((u - px)**2 + (v - py)**2) / 0.012) for px, py in points)
    ax.imshow(heatmap, extent=(center - 6.5, center + 6.5, -18, -9),
              origin="lower", aspect="auto", cmap=cmap, vmin=0, zorder=3)
    text(center, -20.5, label, 7.0, color=CAPG)
prompt_height = crop(17.5, -40, 18, 2)
arrow((26.5, -23), (26.5, -40 + prompt_height), color=CAPG)
for points, marker, color in ((foreground, "+", "#A5FF76"), (background, "x", "#74EEFF")):
    for px, py in points:
        ax.scatter(17.5 + 18 * px, -40 + prompt_height * py, marker=marker,
                   s=18, linewidths=1.0, color=color, zorder=5)
text(26.5, -43, "FG / BG point prompts", 7.5, color=CAPG, bold=True)

# B. Project all current feature levels to a shared channel width.
ab_card(55.5, "B · CAFE", "Context-aware feature enrichment", CAFE, CAFE_BG)
greens = ("#D2EBDD", "#B5DCC5", "#91C5A8")
ab_features(59.5, 16, "Hierarchical encoder features", native_widths, native_sizes, greens, CAFE)
arrow((80, 16), (80, 13), color=CAFE)
box(60.5, 6, 39, 7, "Pool + 1×1 projection", edge=CAFE, size=7.4)
arrow((80, 6), (80, 3), color=CAFE)
ab_features(59.5, -18, "Projected multiscale features", (32, 32, 32),
            (6.5, 6.5, 6.5), greens, CAFE)
# Current multiscale features and causal historical references meet at CMSA.
arrow((69, -18), (69, -22), color=CAFE)
box(59.5, -33, 19, 11, "Causal\nCMSA", edge=CAFE, size=7.6)
box(82, -33, 18.5, 11, edge=CAFE)
text(91.25, -24.1, "Reference features", 5.0, color=CAFE, bold=True)
text(91.25, -27.5, "Conditioning frame", 5.0, color=INK)
text(91.25, -30.5, "Latest valid frame", 5.0, color=INK)
arrow((82, -27.5), (78.5, -27.5), color=CAFE)
arrow((69, -33), (69, -36), color=CAFE)
box(59.5, -44, 41, 8, "Project 32 → 256\nAdd to coarse features", edge=CAFE, size=7.2)

# C. Retention and condensation operate on native memory entries.
card(109, "C · Memory bank", "Retain useful spatial tokens\nand historical entries", BANK, BANK_BG,
     "")
retained = {(0, 1): "#D2BBE8", (1, 2): "#B492D2", (2, 1): "#8660AE"}
text(113, 31.5, "TAMP · Spatial pruning", 8.4, color=BANK, bold=True, align="left")
for row in range(3):
    for column in range(4):
        tile(114 + 4 * column, 22 - 4 * row, 4, 4,
             retained.get((row, column), "#EAE5EF"), "white")
arrow((131, 20), (137, 20), color=BANK)
for index, fill in enumerate(retained.values()):
    tile(138 + 4.4 * index, 18, 4, 4, fill, BANK)
text(122, 9.8, "All spatial\nlocations", 6.8, color=BANK)
text(144.5, 9.8, "Retained spatial\ntokens", 6.45, color=BANK)
ax.hlines(5, 113, 154, color=BANK, linewidth=0.55, alpha=0.45, zorder=3)

text(113, 0.5, "TCIM · Remove redundant\nhistorical entries", 7.5, color=BANK, bold=True, align="left")
for index in range(3):
    box(114 + 5.1 * index, -11, 4.3, 6, edge=BANK, fill="#F0E6F7", radius=0.8)
arrow((130.5, -8), (137, -8), color=BANK)
box(138, -11, 12.8, 6, edge=BANK, fill="#D8C5EB", radius=0.8)
text(121.3, -15.4, "Recent entries", 7.9, color=BANK)
text(144.5, -15.4, "Condensed\nmemory entry", 6.55, color=BANK)
ax.hlines(-20.2, 113, 154, color=BANK, linewidth=0.55, alpha=0.45, zorder=3)

text(113, -25.5, "Insurance memory", 8.4, color=BANK, bold=True, align="left")
for index in range(3):
    box(126 + 5.1 * index, -36.1, 4.3, 6, edge=BANK, fill="#D8C5EB", radius=0.8)
text(133.5, -41, "Selected references", 7.9, color=BANK)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=FIGURES)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
for extension in ("pdf", "png", "svg"):
    fig.savefig(args.output_dir / f"architecture_integrated.{extension}", dpi=300, facecolor="white")
