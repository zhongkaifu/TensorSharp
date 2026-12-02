# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
#
# sheet.py OUT.png LABEL=A.png [LABEL=B.png ...] [--ref A.png] [--width W] [--crop x0,y0,x1,y1] [--mask M.png]: a contact
# sheet of pictures side by side, each labelled with its PSNR against the reference (the first picture unless --ref names
# another; with --mask, inside the mask's white pixels only), and with --crop a second row of that region at its own scale.
import sys
import numpy as np
from PIL import Image, ImageDraw

def psnr(x, y):
    m = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return float('inf') if m == 0 else 10 * np.log10(255.0 ** 2 / m)

args = sys.argv[1:]
out = args.pop(0)
ref = None
width = 640
crop = None
mask = None
items = []
while args:
    a = args.pop(0)
    if a == '--ref': ref = args.pop(0)
    elif a == '--width': width = int(args.pop(0))
    elif a == '--crop': crop = tuple(int(v) for v in args.pop(0).split(','))
    elif a == '--mask': mask = np.asarray(Image.open(args.pop(0)).convert('L')) > 0
    else:
        label, path = a.split('=', 1)
        items.append((label, path))
imgs = [(l, Image.open(p).convert('RGB')) for l, p in items]
r = np.asarray(Image.open(ref).convert('RGB')) if ref else np.asarray(imgs[0][1])
tiles = []
for label, im in imgs:
    a = np.asarray(im)
    if a.shape != r.shape: note = label
    elif mask is not None: note = f"{label}  PSNR {psnr(a[mask], r[mask]):.2f} dB (selection)"
    else: note = f"{label}  PSNR {psnr(a, r):.2f} dB"
    t = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    c = None
    if crop is not None:
        c = im.crop(crop)
        c = c.resize((width, int(c.height * width / c.width)), Image.LANCZOS)
    canvas = Image.new('RGB', (t.width, t.height + 28 + (c.height + 8 if c else 0)), 'white')
    canvas.paste(t, (0, 28))
    if c: canvas.paste(c, (0, 28 + t.height + 8))
    ImageDraw.Draw(canvas).text((6, 6), note, fill='black')
    tiles.append(canvas)
h = max(t.height for t in tiles)
sheet = Image.new('RGB', (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), h), 'white')
x = 0
for t in tiles:
    sheet.paste(t, (x, 0))
    x += t.width + 8
sheet.save(out)
print(out, ' | '.join(f"{l}" for l, _ in items))
