"""Generate a printable writing sheet.  Each COLUMN = one digit (0..9), so the label of
every cell is known from its column -> no manual labelling needed.
Usage:  python make_sheets.py --out sheets/writing_sheet.png
Print it (A4, 100% scale, no 'fit to page'), give one sheet per volunteer."""
import argparse, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from sheet_layout import *

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

def build():
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    # corner markers (solid black squares) used to straighten photos
    for (x, y) in [(MARKER_INSET, MARKER_INSET), (W-MARKER_INSET-MARKER, MARKER_INSET),
                   (MARKER_INSET, H-MARKER_INSET-MARKER), (W-MARKER_INSET-MARKER, H-MARKER_INSET-MARKER)]:
        d.rectangle([x, y, x+MARKER, y+MARKER], fill=0)
    big = ImageFont.truetype(FONT, 34); small = ImageFont.truetype(FONT, 24)
    d.text((W//2, 150), "Arabic-Indic digit writing sheet", font=big, fill=0, anchor="mm")
    d.text((W//2, 200), "Write ONE digit per box, in the column of that digit. Use a dark pen. Stay inside the box.",
           font=small, fill=0, anchor="mm")
    d.text((W//2, 240), "Writer name/ID: ______________________    Sheet no.: ______", font=small, fill=0, anchor="mm")
    hfont = ImageFont.truetype(FONT, 46)
    for c in range(COLS):
        x = GRID_X0 + c*CELL
        d.rectangle([x, HEADER_Y0, x+CELL, HEADER_Y0+CELL], fill=225)
        d.text((x+CELL//2, HEADER_Y0+CELL//2), AR_DIGITS[c], font=hfont, fill=0, anchor="mm")
    for r in range(ROWS+1):
        y = GRID_Y0 + r*CELL
        d.line([GRID_X0, y, GRID_X0+COLS*CELL, y], fill=0, width=2)
    for c in range(COLS+1):
        x = GRID_X0 + c*CELL
        d.line([x, HEADER_Y0, x, GRID_Y0+ROWS*CELL], fill=0, width=2)
    d.line([GRID_X0, HEADER_Y0, GRID_X0+COLS*CELL, HEADER_Y0], fill=0, width=2)
    return img

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="sheets/writing_sheet.png")
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    img = build(); img.save(a.out, dpi=(150, 150))
    img.convert("RGB").save(a.out.replace(".png", ".pdf"), resolution=150)
    print("saved", a.out, "and PDF version")
