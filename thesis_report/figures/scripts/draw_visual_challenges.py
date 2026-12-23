"""Create the three-frame visual-challenges illustration.

The source composite contains the reference row for frames 4, 20, 27, and 41.
This figure selects frames 4, 20, and 41 and labels the visual change in each.
"""

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont


FIGURES = Path(__file__).resolve().parents[1]
SOURCE = FIGURES / "sam2_propagation_drift.png"
OUTPUT = FIGURES / "visual_challenges_successive_frames.png"
PRESENTATION_OUTPUT = FIGURES.parent.parent / "presentation_assets" / OUTPUT.name


def get_font(size: int, bold: bool = False, italic: bool = False):
    for path in ("/System/Library/Fonts/Avenir.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"):
        try:
            index = 2 if italic else (1 if bold else 0)
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_text(draw, x, y, value, size, color, *, bold=False, italic=False, anchor=None):
    draw.text(
        (x, y),
        value,
        font=get_font(size, bold=bold, italic=italic),
        fill=color,
        anchor=anchor,
    )


def main():
    source = Image.open(SOURCE).convert("RGB")
    # Reference-row crops for frame 4, frame 20, and frame 41.
    crops = [
        source.crop((232, 60, 684, 412)),
        source.crop((709, 60, 1161, 412)),
        source.crop((1659, 60, 2111, 412)),
    ]

    width, height = 1900, 900
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    panel_width, panel_height = 500, 390
    panel_x = [110, 700, 1290]

    for x, crop in zip(panel_x, crops):
        crop = crop.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        mask = Image.new("L", (panel_width, panel_height), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, panel_width - 1, panel_height - 1), radius=45, fill=255
        )
        image.paste(crop, (x, 80), mask)

    labels = [
        ("t0  |  Frame 4", "Partially visible target and low contrast"),
        ("t1  |  Frame 20", "Weak boundary and illumination variation"),
        ("t2  |  Frame 41", "Changed viewpoint and target appearance"),
    ]
    for x, (label, caption) in zip(panel_x, labels):
        draw_text(draw, x + panel_width // 2, 515, label, 26, "#1d2935", anchor="ma")
        draw_text(draw, x + panel_width // 2, 565, caption, 22, "#5b6570", anchor="ma")

    draw.line((210, 690, 1685, 690), fill="#777777", width=3)
    draw.polygon([(1685, 690), (1655, 675), (1655, 705)], fill="#777777")
    draw_text(draw, width // 2, 650, "Time", 28, "#5b6570", anchor="ma")
    draw_text(
        draw,
        width // 2,
        755,
        "Visual challenges in successive colonoscopy frames.",
        27,
        "#1d2935",
        italic=True,
        anchor="ma",
    )
    draw_text(
        draw,
        width // 2,
        812,
        "Green contours indicate the reference polyp boundaries.",
        18,
        "#5b6570",
        anchor="ma",
    )

    image.save(OUTPUT)
    PRESENTATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT, PRESENTATION_OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
