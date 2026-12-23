from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'figures' / 'capg_yolo_initialization_cases.png'
OUT = Path(__file__).resolve().parents[3] / 'presentation_assets' / 'capg_qualitative_evaluation.png'

im = Image.open(SRC).convert('RGB')
# Source layout: four equal panels, three rows. Keep the first two rows.
xs = [(319, 930), (955, 1566), (2240, 2850)]
ys = [(120, 600), (625, 1105)]
labels = ['Input with YOLO box', 'CAPG point prompts', 'Predicted mask']
row_titles = [
    'Sequence 2, frame 1 — imperfect detector localization',
    'Sequence 3, frame 3 — no detector box available',
]

font_candidates = [
    '/System/Library/Fonts/Supplemental/Arial.ttf',
    '/Library/Fonts/Arial.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
]
def font(size, bold=False):
    candidates = font_candidates
    if bold:
        candidates = [
            '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
            '/Library/Fonts/Arial Bold.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        ] + candidates
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

W, H = 2400, 1450
canvas = Image.new('RGB', (W, H), 'white')
d = ImageDraw.Draw(canvas)
blue = (23, 95, 148)
d.text((70, 35), 'CAPG qualitative initialization examples', fill=blue, font=font(42, True))
d.text((70, 86), 'CAPG component-level examples (CAFE disabled) showing context-aware point prompts alongside detector localization', fill=(70,70,70), font=font(24))

left = 150
col_w = 700
xgap = 38
xpos = [left + i*(col_w+xgap) for i in range(3)]
# Column labels
for x, lab in zip(xpos, labels):
    box = d.textbbox((0,0), lab, font=font(26, True))
    d.text((x + (col_w-(box[2]-box[0]))/2, 135), lab, fill=(25,25,25), font=font(26, True))

for r, (y0,y1) in enumerate(ys):
    y = 205 + r*560
    d.text((20, y+8), row_titles[r], fill=(35,35,35), font=font(22, True))
    for c, (x0,x1) in enumerate(xs):
        crop = im.crop((x0,y0,x1,y1))
        crop.thumbnail((col_w, 500), Image.Resampling.LANCZOS)
        px = xpos[c] + (col_w-crop.width)//2
        py = y + 42 + (500-crop.height)//2
        canvas.paste(crop, (px,py))
        d.rectangle((px-2,py-2,px+crop.width+1,py+crop.height+1), outline=(210,210,210), width=2)

# Bottom takeaway and source note
d.line((70, 1332, W-70, 1332), fill=(210,210,210), width=2)
d.text((70, 1350), 'Qualitative takeaway: CAPG supplies foreground/background spatial guidance when a detector box is imprecise or missing.', fill=blue, font=font(24, True))
d.text((70, 1390), 'Examples are representative visual evidence. Dice values shown in the prediction panels are frame-level values.', fill=(90,90,90), font=font(19))
OUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUT, quality=95)
print(OUT)
