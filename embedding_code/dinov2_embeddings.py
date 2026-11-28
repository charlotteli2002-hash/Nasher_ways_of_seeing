"""Extract image embeddings from CLIP_images/ in the project folder.
Install: pip install -U "transformers>=4.56" torch torchvision pillow numpy
Uses DINOv2 (public model, no Hugging Face login or access approval needed).
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parent.parent  # project folder (one level above embedding_code)
IMAGE_DIR = ROOT / "CLIP_images"
OUTPUT_DIR = ROOT / "dinov2_output"
MODEL_ID = "facebook/dinov2-base"
REVISION = "main"
BATCH_SIZE = 8
IMAGE_SIZE = 224  # must be divisible by DINOv2 patch size (14)
PATCH_SIZE = 14
POOLING = "cls"  # "cls" or "mean"
NORMALIZE = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if POOLING not in {"cls", "mean"}:
        raise ValueError("POOLING must be cls or mean")
    if BATCH_SIZE < 1 or IMAGE_SIZE < PATCH_SIZE or IMAGE_SIZE % PATCH_SIZE:
        raise ValueError(f"Use a positive batch size and image size divisible by {PATCH_SIZE}")
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)
    paths = sorted(
        (p for p in IMAGE_DIR.iterdir()
         if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}),
        key=lambda p: p.name,
    )
    if not paths:
        raise FileNotFoundError(f"No JPG images in {IMAGE_DIR}")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=REVISION
    ).to(DEVICE).eval()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vectors, metadata, failures = [], [], []
    with torch.inference_mode():
        for start in range(0, len(paths), BATCH_SIZE):
            images, valid_paths = [], []
            for path in paths[start:start + BATCH_SIZE]:
                try:
                    with Image.open(path) as image:
                        images.append(ImageOps.exif_transpose(image).convert("RGB"))
                    valid_paths.append(path)
                except Exception as exc:
                    failures.append({"filename": path.name, "error": str(exc)})
            if not images:
                continue
            inputs = processor(
                images=images,
                size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
                do_center_crop=False, return_tensors="pt",
            ).to(DEVICE)
            outputs = model(**inputs)
            tokens = outputs.last_hidden_state
            if POOLING == "cls":
                embeddings = tokens[:, 0]
            else:
                first_patch = 1 + getattr(model.config, "num_register_tokens", 0)
                embeddings = tokens[:, first_patch:].mean(dim=1)
            if NORMALIZE:
                embeddings = F.normalize(embeddings, p=2, dim=1)
            for path, vector in zip(valid_paths, embeddings.cpu().float().numpy()):
                metadata.append({
                    "embedding_index": len(vectors),
                    "filename": path.name,
                    "image_path": str(path.relative_to(ROOT)),
                })
                vectors.append(vector)
            print(f"Processed {min(start + BATCH_SIZE, len(paths))}/{len(paths)}")
    write_csv(OUTPUT_DIR / "failures.csv", failures, ["filename", "error"])
    if not vectors:
        raise RuntimeError("No images processed; check failures.csv")
    matrix = np.stack(vectors)
    np.save(OUTPUT_DIR / "embeddings.npy", matrix)
    write_csv(OUTPUT_DIR / "metadata.csv", metadata,
              ["embedding_index", "filename", "image_path"])
    settings = {
        "model": MODEL_ID, "revision": REVISION,
        "image_size": IMAGE_SIZE, "pooling": POOLING,
        "normalized": NORMALIZE, "shape": list(matrix.shape),
    }
    (OUTPUT_DIR / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print(f"Saved {matrix.shape} embeddings to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
