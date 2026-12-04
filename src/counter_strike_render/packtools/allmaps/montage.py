"""montage.py OUT.png MAP [MAP...]: frames 0, 4, 8 of each map's torch PNGs,
one row per map, labelled, plus near-black pixel fraction per frame."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
out, maps = sys.argv[1], sys.argv[2:]
W, H = 480, 270
rows = []
for m in maps:
    d = f"vout/{m}/png"
    fs = sorted(os.listdir(d)) if os.path.isdir(d) else []
    pick = [fs[i] for i in (0, len(fs) // 2, len(fs) - 1)] if fs else []
    row = Image.new("RGB", (W * 3, H))
    for j, f in enumerate(pick):
        im = Image.open(os.path.join(d, f)).convert("RGB")
        a = np.asarray(im)
        nb = (a.max(-1) < 12).mean() * 100
        im = im.resize((W, H))
        row.paste(im, (j * W, 0))
        dr = ImageDraw.Draw(row)
        dr.rectangle([j * W, 0, j * W + 300, 16], fill=(0, 0, 0))
        dr.text((j * W + 4, 3), f"{m} {f} black {nb:.2f}%", fill=(255, 255, 0))
        print(m, f, f"near-black {nb:.2f}%")
    rows.append(row)
img = Image.new("RGB", (W * 3, H * len(rows)))
for i, r in enumerate(rows):
    img.paste(r, (0, i * H))
img.save(out)
