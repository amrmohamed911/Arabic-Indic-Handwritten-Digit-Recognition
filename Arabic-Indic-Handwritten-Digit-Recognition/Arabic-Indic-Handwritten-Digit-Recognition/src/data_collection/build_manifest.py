"""Scan dataset/mad and dataset/team, write dataset/manifest.csv (one row per image with its SOURCE) and
dataset/DATASET_DOC.md (counts per class per source) - this is the documentation Samuel needs.
Run:  python build_manifest.py --root dataset"""
import os, glob, csv, argparse, collections

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="dataset"); a = ap.parse_args()
rows = []
for f in glob.glob(os.path.join(a.root, "mad", "*", "[0-9]", "*.png")):          # mad/<split>/<label>/x.png
    p = f.split(os.sep); rows.append((os.path.relpath(f, a.root), int(p[-2]), "madbase", "MADBase", p[-3]))
for f in glob.glob(os.path.join(a.root, "team", "[0-9]", "*.png")):              # team/<label>/<writer>_...png
    p = f.split(os.sep); rows.append((os.path.relpath(f, a.root), int(p[-2]), "team", os.path.basename(f).split("_")[0], "none"))
rows.sort()
with open(os.path.join(a.root, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["path", "label", "source", "writer", "original_split"]); w.writerows(rows)

cnt = collections.Counter((r[2], r[1]) for r in rows)
writers = sorted({r[3] for r in rows if r[2] == "team"})
def line(src): return " | ".join(str(cnt.get((src, l), 0)) for l in range(10))
tot = lambda src: sum(cnt.get((src, l), 0) for l in range(10))
md = f"""# Dataset documentation (Abdelrahman - Phase 1: data collection)

## 1. Ready-made dataset
- Name: **MADBase** (Arabic Handwritten Digits Database), loaded from Hugging Face: `MagedSaeed/MADBase`
  https://huggingface.co/datasets/MagedSaeed/MADBase
- Content: grayscale 28x28 handwritten Arabic-Indic digits, labels 0-9. Original train/test split kept in `mad/<split>/`.
- Label mapping (verified visually with `mad_label_check.png`): label k = the k-th Arabic-Indic digit (0=٠, 1=١, ... 9=٩).  <!-- TODO: confirm after looking at mad_label_check.png -->

## 2. Team-collected samples
- Method: printed writing sheet (`make_sheets.py`): one column per digit, 12 boxes per column, 4 black corner squares.
  Each volunteer wrote one sheet in dark pen. Sheets were photographed/scanned (flat, no shadow, all 4 squares visible).
- `crop_sheet.py` straightens each photo using the corner squares, cuts every box, drops empty boxes,
  converts to white-digit-on-black 28x28 (same style as MADBase) and saves it in the folder of its column (= its label).
- Original photos/scans kept in `scans/` as reference.
- Volunteers: {len(writers)}  ({", ".join(writers) if writers else "-"})
- Total team images: **{tot("team")}**

## 3. Images per class
| source | total | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| madbase | {tot("madbase")} | {line("madbase")} |
| team | {tot("team")} | {line("team")} |

## 4. Folder structure
```
dataset/
  mad/<train|test>/<0..9>/mad_*.png      # ready-made dataset
  team/<0..9>/<writer>_<sheet>_r<row>_c<col>.png   # our samples (28x28)
  team_raw/<0..9>/                       # 64x64 versions (for checking)
  team_debug/*_warped.png                # straightened sheets (to check the alignment)
  manifest.csv                           # path,label,source,writer,original_split
```
## 5. Notes for Samuel
- Keep `source` (madbase/team) and `writer` from manifest.csv when merging.
- Team images are few: split team data **by writer** (not randomly) so the same person is not in train and test.
- Image style: 28x28, white digit on black background, 0-255. If you invert/normalize, do it for both sources.
"""
open(os.path.join(a.root, "DATASET_DOC.md"), "w", encoding="utf-8").write(md)
print("rows:", len(rows)); print(md.split("## 3.")[1].split("## 4.")[0])
