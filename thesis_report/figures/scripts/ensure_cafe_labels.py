"""Ensure CAFE labels in exported thesis figures.

The figures are raster exports whose masks and contours must remain unchanged.
Only the black label regions are redrawn on their white annotation backgrounds.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def replace_word(path: Path, regions: list[tuple[tuple[int, int, int, int], tuple[int, int], int]]) -> None:
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for rectangle, origin, size in regions:
        draw.rectangle(rectangle, fill="white")
        font = ImageFont.truetype(FONT, size)
        draw.text(origin, "CAFE", fill="black", font=font)
    image.save(path)


# Four repeated row headers and the colour legend in the appendix example.
replace_word(
    ROOT / "cafe_decoder_enrichment_examples.png",
    [
        ((1798, 14, 1904, 53), (1808, 17), 30),
        ((1798, 681, 1904, 720), (1808, 684), 30),
        ((1798, 1346, 1904, 1385), (1808, 1349), 30),
        ((1798, 2011, 1904, 2050), (1808, 2014), 30),
        ((1475, 2668, 1574, 2707), (1485, 2670), 28),
    ],
)

# The compact propagation examples use the same legacy label twice.
replace_word(
    ROOT / "cafe_propagation_examples.png",
    [
        ((932, 48, 1000, 84), (939, 50), 24),
        ((932, 450, 1000, 486), (939, 452), 24),
    ],
)

# This older, unused overview export is kept terminology-consistent as well.
replace_word(
    ROOT / "architecture_overview.png",
    [((720, 1354, 842, 1393), (729, 1357), 28)],
)

