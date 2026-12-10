"""One contact sheet of every gallery panel's real-vs-sim tiles: stack colour, 1 epoch raw, model colour.

  python -m pipeline.sim.contact --out data/ml/journey/contact-sheet.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from pipeline.ml.epochs import OUT

TILE = 300  # gallery tile size
PICK = ((1, 0), (0, 1), (1, 1))  # (col, row) of model colour, 1 epoch raw, stack colour in a panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT / "journey"))
    ap.add_argument("--out", default=str(OUT / "journey" / "contact-sheet.png"))
    a = ap.parse_args()
    panels = sorted(Path(a.dir).glob("sim-*-panel.png"))
    w = 200
    sheet = Image.new("RGB", (w * 3 + 160, w * len(panels) + 20), (10, 10, 10))
    d = ImageDraw.Draw(sheet)
    for k, lab in enumerate(("model colour", "1 epoch raw counts", "stack colour")):
        d.text((160 + w * k + 4, 4), lab, fill=(255, 255, 0))
    for i, p in enumerate(panels):
        im = Image.open(p).convert("RGB")
        d.text((4, 20 + w * i + w // 2), p.stem.replace("-panel", ""), fill=(255, 255, 255))
        for k, (c, r) in enumerate(PICK):
            t = im.crop((c * TILE, 18 + r * TILE, (c + 1) * TILE, 18 + (r + 1) * TILE)).resize((w, w))
            sheet.paste(t, (160 + w * k, 20 + w * i))
    sheet.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
