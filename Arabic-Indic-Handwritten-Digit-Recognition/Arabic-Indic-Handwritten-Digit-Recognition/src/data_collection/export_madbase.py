"""Export MADBase (Hugging Face: MagedSaeed/MADBase) to folders:  dataset/mad/<split>/<label>/*.png
Run in Colab / locally with internet:   pip install datasets pillow ; python export_madbase.py
Also writes dataset/mad_label_check.png : one example per label (LOOK AT IT: label 0 must be the dot ٠,
1 must be ١ ... 9 must be ٩) -> this is how you verify the class-to-digit mapping."""
import os, argparse
from datasets import load_dataset
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="dataset/mad")
ap.add_argument("--max-per-class", type=int, default=None, help="optional cap per class per split")
a = ap.parse_args()
ds = load_dataset("MagedSaeed/MADBase")
print(ds)
seen = {}
for split in ds.keys():
    counts = {}
    for i, ex in enumerate(ds[split]):
        lab = int(ex["label"])
        if a.max_per_class and counts.get(lab, 0) >= a.max_per_class: continue
        d = os.path.join(a.out, split, str(lab)); os.makedirs(d, exist_ok=True)
        ex["image"].convert("L").save(os.path.join(d, f"mad_{split}_{i:05d}.png"))
        counts[lab] = counts.get(lab, 0) + 1
        seen.setdefault(lab, ex["image"].convert("L"))
    print(split, dict(sorted(counts.items())))
# mapping check image: label under each example
sheet = Image.new("L", (10*112, 140), 0); dr = ImageDraw.Draw(sheet)
for lab in range(10):
    if lab in seen:
        sheet.paste(seen[lab].resize((112, 112), Image.NEAREST), (lab*112, 0))
    dr.text((lab*112+50, 118), f"label {lab}", fill=255)
sheet.save(os.path.join(os.path.dirname(a.out.rstrip('/')) or ".", "mad_label_check.png"))
print("saved mapping check image")
