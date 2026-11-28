import csv
import numpy as np

EMB_PATH = "hsv_output/hsv_embeddings.npy"
META_PATH = "hsv_output/metadata.csv"
VEC_OUT = "hsv_output/hsv_vectors.tsv"
META_OUT = "hsv_output/hsv_metadata.tsv"

# Load embeddings
emb = np.load(EMB_PATH)
print("embeddings:", emb.shape)

# Load metadata (utf-8-sig strips the BOM)
with open(META_PATH, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

# Put rows in the same order as the embedding rows
rows.sort(key=lambda r: int(r["embedding_index"]))

if len(rows) != len(emb):
    raise ValueError(
        f"Row mismatch: {len(rows)} metadata rows vs {len(emb)} embeddings"
    )
for i, r in enumerate(rows):
    if int(r["embedding_index"]) != i:
        raise ValueError(
            f"embedding_index gap/mismatch at row {i}: {r['embedding_index']}"
        )

# Vectors TSV: no header, one row per embedding
np.savetxt(VEC_OUT, emb, delimiter="\t", fmt="%.6f")

# Metadata TSV: header row needed because there's more than one column
cols = ["embedding_index", "filename", "image_path"]
with open(META_OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([str(r[c]).replace("\t", " ").replace("\n", " ") for c in cols])

print("wrote", VEC_OUT, "and", META_OUT)

# ---------------------------------------------------------------------------
# Sprite image + projector config for projector.tensorflow.org
# ---------------------------------------------------------------------------
import json
import math
from pathlib import Path

from PIL import Image

SPRITE_OUT = "hsv_output/hsv_sprite.png"
CONFIG_OUT = "hsv_output/projector_config.json"
THUMB = 100  # px per thumbnail; grid * THUMB must stay <= 8192

# Public base URL where the files will be hosted (e.g. GitHub raw URL of the
# folder holding the TSVs and sprite). Replace before uploading the config.
BASE_URL = "https://raw.githubusercontent.com/<user>/<repo>/main/hsv_output"

ROOT = Path(__file__).resolve().parent

n = len(rows)
grid = math.ceil(math.sqrt(n))
if grid * THUMB > 8192:
    raise ValueError(f"Sprite too large ({grid * THUMB}px); lower THUMB")

sprite = Image.new("RGB", (grid * THUMB, grid * THUMB), (255, 255, 255))
missing = []
for i, r in enumerate(rows):  # rows are sorted by embedding_index
    img_path = ROOT / r["image_path"].replace("\\", "/")
    try:
        with Image.open(img_path) as im:
            img = im.convert("RGB")
    except (FileNotFoundError, OSError):
        missing.append(str(img_path))
        continue  # leave this square blank so later squares stay aligned
    img.thumbnail((THUMB, THUMB))
    x = (i % grid) * THUMB + (THUMB - img.width) // 2
    y = (i // grid) * THUMB + (THUMB - img.height) // 2
    sprite.paste(img, (x, y))

sprite.save(SPRITE_OUT)
print(f"wrote {SPRITE_OUT} ({grid}x{grid} grid, {THUMB}px thumbs)")
if missing:
    print(f"warning: {len(missing)} images could not be opened, e.g. {missing[0]}")

config = {
    "embeddings": [
        {
            "tensorName": "Nasher HSV",
            "tensorShape": list(emb.shape),
            "tensorPath": f"{BASE_URL}/{Path(VEC_OUT).name}",
            "metadataPath": f"{BASE_URL}/{Path(META_OUT).name}",
            "sprite": {
                "imagePath": f"{BASE_URL}/{Path(SPRITE_OUT).name}",
                "singleImageDim": [THUMB, THUMB],
            },
        }
    ]
}
with open(CONFIG_OUT, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
print("wrote", CONFIG_OUT)
print(f"open: https://projector.tensorflow.org/?config={BASE_URL}/{Path(CONFIG_OUT).name}")
