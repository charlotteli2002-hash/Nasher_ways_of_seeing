import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # project folder (one level above embedding_code)
IMAGE_DIR = ROOT / "CLIP_images"
OUTPUT_DIR = ROOT / "hsv_output"

# Adjustable histogram bins: hue, saturation, brightness.
BINS = (24, 8, 16)
MAX_IMAGE_SIZE = 512


def load_image(path):
    # Supports Windows paths containing non-ASCII characters.
    image = cv2.imdecode(
        np.fromfile(path, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError("Could not decode image")
    return image


def hsv_embedding(image):
    """Create a square-rooted, normalized HSV colour histogram."""
    height, width = image.shape[:2]
    scale = min(1.0, MAX_IMAGE_SIZE / max(height, width))

    if scale < 1.0:
        image = cv2.resize(
            image,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    histogram = (
        cv2.calcHist(
            [hsv],
            channels=[0, 1, 2],
            mask=None,
            histSize=list(BINS),
            ranges=[0, 180, 0, 256, 0, 256],
        )
        .flatten()
        .astype(np.float32)
    )

    histogram /= max(float(histogram.sum()), 1.0)

    # Euclidean distances between these vectors correspond
    # to Hellinger distance, up to a constant factor.
    return np.sqrt(histogram)


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

    # Case-insensitive extension matching; deterministic row order.
    image_paths = sorted(
        (
            path
            for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
        ),
        key=lambda path: path.name,
    )

    if not image_paths:
        raise FileNotFoundError(f"No JPG images found in {IMAGE_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    embeddings = []
    metadata = []
    failures = []

    for index, path in enumerate(image_paths):
        try:
            image = load_image(path)
            vector = hsv_embedding(image)

            metadata.append(
                {
                    "embedding_index": len(embeddings),
                    "filename": path.name,
                    "image_path": str(path.relative_to(ROOT)),
                }
            )
            embeddings.append(vector)

            print(f"[{index + 1}/{len(image_paths)}] OK: {path.name}")

        except Exception as exc:
            failures.append(
                {
                    "filename": path.name,
                    "error": str(exc),
                }
            )
            print(f"[{index + 1}/{len(image_paths)}] " f"FAILED: {path.name}: {exc}")

    write_csv(
        OUTPUT_DIR / "failures.csv",
        failures,
        ["filename", "error"],
    )

    if not embeddings:
        raise RuntimeError("No images processed. See hsv_output/failures.csv")

    matrix = np.stack(embeddings)
    np.save(OUTPUT_DIR / "hsv_embeddings.npy", matrix)

    write_csv(
        OUTPUT_DIR / "metadata.csv",
        metadata,
        ["embedding_index", "filename", "image_path"],
    )

    print(
        f"\nSaved {matrix.shape[0]} embeddings "
        f"with {matrix.shape[1]} dimensions each."
    )
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
