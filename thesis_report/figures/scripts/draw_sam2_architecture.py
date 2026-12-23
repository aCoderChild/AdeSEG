"""Draw the simplified SAM 2 architecture diagram used in Chapter 2.

The layout follows the supplied revision of the figure. The diagram is kept
as vector PDF/SVG output so that labels remain sharp in the thesis PDF.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Ellipse


OUT = Path(__file__).resolve().parents[1]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)

fig, ax = plt.subplots(figsize=(7.2, 8.4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, 120)
ax.axis("off")

INK = "#202833"
GRAY = "#7F8EA3"
BLUE = "#3F82D8"
PURPLE = "#9456D3"
GREEN = "#3A8B70"
LIGHTBLUE = "#EAF2FB"
LIGHTPURPLE = "#F0EAF9"
LIGHTGREEN = "#EAF5F0"
LIGHTGRAY = "#F2F4F7"


def box(x, y, w, h, title, subtitle="", *, edge=GRAY, face=LIGHTGRAY,
        fs=10.5, subfs=8.2, title_y=None):
    """Add a rounded module box and its centered label."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=2",
            facecolor=face, edgecolor=edge, linewidth=1.8, zorder=2,
        )
    )
    if subtitle:
        if title_y is None:
            title_y = 0.64
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=INK, zorder=5)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=subfs, color=INK, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=INK, zorder=5)


def arrow(points, *, color=GRAY, dashed=False, lw=1.8, mutation=12):
    """Draw a routed line with an arrowhead at its final segment."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw,
            linestyle="--" if dashed else "-", zorder=1)
    ax.add_patch(
        FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                        mutation_scale=mutation, color=color, linewidth=lw,
                        zorder=4)
    )


# Main modules. The left and right columns intentionally remain separate so
# the prompt and memory paths can be read without crossing module labels.
box(6, 105.5, 44, 10.5, "Current frame", fs=10.5)
box(59, 105.5, 36, 10.5, "Spatial prompt", "When available",
    edge=BLUE, face=LIGHTBLUE, fs=10.5, subfs=8.2)
box(6, 82, 44, 18.5, "Image encoder", edge=BLUE, face=LIGHTBLUE, fs=10.5, title_y=0.95)
for x, w, h in ((11, 8, 7), (23, 7, 6), (35, 6, 5)):
    ax.add_patch(
        FancyBboxPatch(
            (x, 84.2), w, h,
            boxstyle="round,pad=.15,rounding_size=.7",
            facecolor="#B8D0EC", edgecolor=BLUE, linewidth=1.2, zorder=3,
        )
    )
box(59, 89.7, 36, 10.8, "Prompt encoder", edge=BLUE, face=LIGHTBLUE, fs=10.5)
box(6, 60.8, 44, 13, "Memory attention", "Retrieve target evidence",
    edge=PURPLE, face=LIGHTPURPLE, fs=10.5, subfs=8.2)
box(63, 57.4, 32, 16, "Memory bank", edge=PURPLE, face=LIGHTPURPLE, fs=10.5, title_y=0.90)
for x in (68, 77, 86):
    ax.add_patch(
        FancyBboxPatch(
            (x, 61.0), 5.3, 4.5,
            boxstyle="round,pad=.15,rounding_size=.6",
            facecolor="#CDB8E8", edgecolor=PURPLE, linewidth=1.2, zorder=3,
        )
    )
box(6, 39.9, 44, 12, "Mask decoder", edge=GREEN, face=LIGHTGREEN, fs=10.5)
box(6, 20.3, 44, 13.8, "", edge=GREEN, face=LIGHTGREEN)
ax.add_patch(Ellipse((14.5, 27.2), 10, 7, facecolor="#72AA99",
                     edgecolor="none", zorder=3))
ax.text(35, 28.8, "Predicted", ha="center", va="center", fontsize=10.5,
        fontweight="bold", color=INK, zorder=5)
ax.text(35, 25.6, "mask", ha="center", va="center", fontsize=10.5,
        fontweight="bold", color=INK, zorder=5)
box(6, 5.5, 44, 8.6, "Segmentation output", edge=GRAY, face=LIGHTGRAY,
    fs=10)
box(59, 20.3, 36, 13.8, "Memory encoder", "Mask-conditioned write",
    edge=PURPLE, face=LIGHTPURPLE, fs=10.5, subfs=8.2)

# Native processing flow.
arrow([(28, 105.5), (28, 100.5)])
arrow([(77, 105.5), (77, 100.5)])
arrow([(28, 82), (28, 75.8)])
arrow([(28, 60.8), (28, 51.9)])
arrow([(28, 39.9), (28, 34.1)])
arrow([(28, 20.3), (28, 14.1)])
arrow([(50, 27.2), (59, 27.2)])
arrow([(77, 34.1), (77, 57.4)], color=PURPLE)
ax.text(80, 46, "Write", fontsize=8, color=PURPLE, va="center", zorder=5)
arrow([(63, 65.4), (50, 65.4)], color=PURPLE)

# Prompt information is routed to the mask decoder through the right side of
# the left column, leaving the memory-attention box visually unobstructed.
arrow([(59, 95.1), (54, 95.1), (54, 45.9), (50, 45.9)], color=GRAY, lw=1.5)

# Dashed encoder-feature pathway. It enters the decoder on the left and also
# carries the high-resolution features around the right edge to the memory
# encoder, as shown in the supplied revision.
arrow([(6, 91), (4, 91), (4, 45.9), (6, 45.9)], color=BLUE, dashed=True, lw=1.4)
arrow([(50, 96.5), (97, 96.5), (97, 27.2), (95, 27.2)],
      color=BLUE, dashed=True, lw=1.4)

# Dashed feedback path for retained memory entries.
arrow([(95, 65.4), (97, 65.4), (97, 27.2), (95, 27.2)],
      color=PURPLE, dashed=True, lw=1.4)

# Legend.
ax.plot([7, 12], [2.8, 2.8], color=BLUE, linewidth=1.4, linestyle="--")
ax.text(14, 2.7, "Encoder feature pathways", fontsize=8, color=INK,
        ha="left", va="center")
ax.plot([59, 64], [2.8, 2.8], color=PURPLE, linewidth=1.8)
ax.text(66, 2.7, "Memory operations", fontsize=8, color=INK,
        ha="left", va="center")

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"sam2_architecture_simplified.{ext}", dpi=300,
                bbox_inches="tight", pad_inches=.08, facecolor="white")
plt.close(fig)
