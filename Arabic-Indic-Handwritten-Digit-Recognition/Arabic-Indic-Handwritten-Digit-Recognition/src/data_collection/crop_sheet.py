"""Turn photos/scans of filled writing sheets into labelled single-digit images.
Usage:
  python crop_sheet.py --input scans/ --writer-from-filename --out dataset/team
Filename convention: <writerID>_<anything>.jpg   e.g.  w01_sheet1.jpg  -> writer 'w01'
Output:  dataset/team/<label>/<writer>_<sheet>_r<row>_c<col>.png   (28x28, MADBase style)
         dataset/team_raw/<label>/...  (bigger 64x64 crops kept for checking)
         dataset/team_debug/<sheet>_warped.png  (look at these to verify the straightening)
"""
import argparse, os, glob
import numpy as np, cv2
from sheet_layout import *

DOT_PX = 0    # 0 = disabled. MADBase zeros are size-normalised (look like a big blob in the dataset), so we scale ours the same way.
              # Set e.g. 22 only if you want tiny dots to stay tiny.

def order_pts(p):
    s = p.sum(1); d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)  # TL,TR,BR,BL

def find_markers(gray):
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.0002*h*w or a > 0.02*h*w: continue
        x, y, bw, bh = cv2.boundingRect(c)
        if not (0.7 < bw/bh < 1.4): continue
        if a/(bw*bh) < 0.8: continue          # must be a filled square
        cands.append((a, c))
    if len(cands) < 4: return None
    cands = sorted(cands, key=lambda t: -t[0])[:8]
    # choose, for each image corner, the candidate closest to it
    centers = np.array([c.reshape(-1, 2).mean(0) for _, c in cands])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    pts = []
    for cr in corners:
        pts.append(centers[np.argmin(((centers-cr)**2).sum(1))])
    pts = np.array(pts, np.float32)
    if len({tuple(p) for p in pts}) < 4: return None
    return order_pts(pts)

def warp(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    pts = find_markers(gray)
    if pts is None: return None
    # marker centres in the canonical sheet
    m = MARKER_INSET + MARKER/2
    dst = np.array([[m, m], [W-m, m], [W-m, H-m], [m, H-m]], np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=255)

def digit_from_cell(cell, margin=12, min_ink_px=18, min_contrast=60):
    """Returns (28x28 white-on-black MADBase-style digit, 64x64 raw) or None if the cell is empty."""
    c = cell[margin:-margin, margin:-margin]
    c = cv2.GaussianBlur(c, (3, 3), 0)
    if float(np.median(c)) - float(c.min()) < min_contrast: return None   # nothing dark enough = empty cell
    _, th = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # ink = white
    # drop components that touch the border (leftovers of grid lines)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    clean = np.zeros_like(th); hh, ww = th.shape
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches = x == 0 or y == 0 or x+bw >= ww or y+bh >= hh
        if a < 10 or touches: continue                                            # tiny noise / grid line
        clean[lab == i] = 255
    if clean.sum()/255 < min_ink_px: return None   # empty cell (note: Arabic-Indic zero is a small DOT, so keep this low)
    ys, xs = np.where(clean > 0)
    crop = clean[ys.min():ys.max()+1, xs.min():xs.max()+1]
    def place(crop, size, inner):
        h, w = crop.shape
        if max(h, w) < DOT_PX:      # Arabic-Indic zero is a small DOT: do NOT enlarge it to fill the box
            s = size/(CELL-2*12)     # same neutral scale as the rest of the cell (cell -> image)
        else:
            s = inner/max(h, w)
        crop = cv2.resize(crop, (max(1, round(w*s)), max(1, round(h*s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((size, size), np.uint8)
        M = cv2.moments(crop); cy, cx = (M["m01"]/M["m00"], M["m10"]/M["m00"]) if M["m00"] else crop.shape
        oy = int(round(size/2-cy)); ox = int(round(size/2-cx))
        oy = np.clip(oy, 0, size-crop.shape[0]); ox = np.clip(ox, 0, size-crop.shape[1])
        canvas[oy:oy+crop.shape[0], ox:ox+crop.shape[1]] = crop
        return canvas
    return place(crop, 28, 20), place(crop, 64, 46)

def process_sheet(path, out_dir, writer, report):
    img = cv2.imread(path)
    if img is None: report.append((path, "cannot read")); return 0
    sheet = os.path.splitext(os.path.basename(path))[0]   # starts with the writer id, e.g. w01_sheet1
    w = warp(img)
    if w is None: report.append((path, "corner markers not found - retake photo (all 4 black squares visible)")); return 0
    os.makedirs(os.path.join(out_dir, "..", "team_debug"), exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "..", "team_debug", sheet+"_warped.png"), w)
    saved = 0
    for r in range(ROWS):
        for c in range(COLS):
            x, y = GRID_X0+c*CELL, GRID_Y0+r*CELL
            res = digit_from_cell(w[y:y+CELL, x:x+CELL])
            if res is None: continue
            for tag, im in (("", res[0]), ("_raw", res[1])):
                d = os.path.join(out_dir if tag == "" else out_dir+"_raw", str(c)); os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, f"{sheet}_r{r:02d}_c{c}.png"), im)
            saved += 1
    return saved

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--out", default="dataset/team")
    a = ap.parse_args()
    files = sorted(sum([glob.glob(os.path.join(a.input, e)) for e in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")], []))
    report, total = [], 0
    for f in files:
        writer = os.path.basename(f).split("_")[0]
        n = process_sheet(f, a.out, writer, report); total += n
        print(f"{os.path.basename(f)}: {n} digits saved")
    for p, msg in report: print("WARNING", p, "->", msg)
    print("TOTAL", total)
