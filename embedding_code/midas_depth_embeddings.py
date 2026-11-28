"""
Depth-only image embeddings with MiDaS v2.1 (CNN backbone).

Reads the images already downloaded by CLIP.py into CLIP_images/ (no downloading).
Each image's id is its file name without .jpg, i.e. the Nasher object number,
so results can be joined to CLIP_embeddings_index.csv on "Object number".

Usage:
    python midas_depth_embeddings.py                 # uses CLIP_images/
    python midas_depth_embeddings.py some_folder     # any other folder of images

Outputs (in depth_out/):
    depth_raw/         raw MiDaS depth maps (.npy), so you can re-featurize without re-running the model
    depth_preview/     colorized depth maps (.png) to inspect by eye
    metadata.csv       id, file, status, width, height
    failed_images.txt  images that could not be processed
    embeddings.npz     feature blocks: grid, hist, stats, plus ids/files
    umap_depth.png     2D map of the corpus by depth, with thumbnails
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

# ---------------- parameters ----------------
MODEL_TYPE = "MiDaS"   # MiDaS v2.1 large (ResNeXt-101). "MiDaS_small" = EfficientNet-Lite3, much faster
GRID = 16              # depth layout grid -> GRID*GRID dims
BINS = 32              # depth histogram bins
CLIP_PCT = (2, 98)     # robust normalization percentiles
IMG_DIR = "CLIP_images"  # images downloaded by CLIP.py
OUT = "depth_out"
IMG_EXTS = (".jpg", ".jpeg", ".png")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder (one level above embedding_code)
# --------------------------------------------


def list_images(folder):
    if not os.path.isdir(folder):
        sys.exit(f"Folder '{folder}' not found. Run CLIP.py first to download the images.")
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMG_EXTS))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalize(depth):
    lo, hi = np.percentile(depth, CLIP_PCT)
    return np.clip((depth - lo) / (hi - lo + 1e-8), 0, 1)


def featurize(dn):
    """dn: normalized depth map in [0,1], higher = closer (MiDaS outputs inverse depth)."""
    grid = cv2.resize(dn, (GRID, GRID), interpolation=cv2.INTER_AREA).flatten()
    hist = np.histogram(dn, bins=BINS, range=(0, 1))[0].astype(np.float32) / dn.size
    h = dn.shape[0]
    stats = np.array([
        dn.mean(),                                   # overall closeness
        dn.std(),                                    # depth spread (flat vs deep)
        (dn > 0.66).mean(),                          # share of near pixels
        (dn < 0.33).mean(),                          # share of far pixels
        dn[: h // 3].mean() - dn[-h // 3:].mean(),   # top-vs-bottom gradient (horizon / ground-plane cue)
    ], dtype=np.float32)
    return grid.astype(np.float32), hist, stats


def main(img_dir):
    for sub in ["depth_raw", "depth_preview"]:
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    device = pick_device()
    print(f"Device: {device} | model: {MODEL_TYPE}")
    midas = torch.hub.load("intel-isl/MiDaS", MODEL_TYPE, trust_repo=True).to(device).eval()
    tfs = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = tfs.small_transform if MODEL_TYPE == "MiDaS_small" else tfs.default_transform

    paths = list_images(img_dir)
    print(f"Found {len(paths)} images in {img_dir}/")

    meta, failed = [], []
    ids, kept_paths, grids, hists, stats_all = [], [], [], [], []

    for i, path in enumerate(paths):
        idx = os.path.splitext(os.path.basename(path))[0]  # object number
        try:
            img = Image.open(path).convert("RGB")
            rgb = np.array(img)

            with torch.no_grad():
                batch = transform(rgb).to(device)
                pred = midas(batch)
                pred = F.interpolate(pred.unsqueeze(1), size=rgb.shape[:2],
                                     mode="bicubic", align_corners=False).squeeze()
            depth = pred.cpu().numpy().astype(np.float32)
            np.save(os.path.join(OUT, "depth_raw", f"{idx}.npy"), depth)

            dn = normalize(depth)
            preview = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cv2.imwrite(os.path.join(OUT, "depth_preview", f"{idx}.png"), preview)

            g, h, s = featurize(dn)
            ids.append(idx); kept_paths.append(path)
            grids.append(g); hists.append(h); stats_all.append(s)
            meta.append({"id": idx, "file": path, "status": "ok", "width": img.width, "height": img.height})
            print(f"[{i + 1}/{len(paths)}] {idx} ok")
        except Exception as e:
            failed.append(f"{path}\t{e}")
            meta.append({"id": idx, "file": path, "status": f"failed: {e}", "width": None, "height": None})
            print(f"[{i + 1}/{len(paths)}] {idx} FAILED: {e}")

    pd.DataFrame(meta).to_csv(os.path.join(OUT, "metadata.csv"), index=False)
    with open(os.path.join(OUT, "failed_images.txt"), "w") as f:
        f.write("\n".join(failed))

    if not ids:
        print("No images processed.")
        return

    np.savez(os.path.join(OUT, "embeddings.npz"),
             ids=np.array(ids), files=np.array(kept_paths),
             grid=np.stack(grids), hist=np.stack(hists), stats=np.stack(stats_all))
    print(f"Saved embeddings for {len(ids)} images; {len(failed)} failed.")

    plot_umap(kept_paths, np.stack(grids), np.stack(hists), np.stack(stats_all))


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def plot_umap(paths, grid, hist, stats):
    try:
        import umap
        import matplotlib.pyplot as plt
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    except ImportError:
        print("Install umap-learn and matplotlib to get the map.")
        return

    # z-score each block, then weight blocks equally regardless of their length
    blocks = [zscore(b) / np.sqrt(b.shape[1]) for b in (grid, hist, stats)]
    X = np.hstack(blocks)
    coords = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean",
                       random_state=0).fit_transform(X)
    np.save(os.path.join(OUT, "umap_coords.npy"), coords)

    fig, ax = plt.subplots(figsize=(16, 16))
    ax.scatter(coords[:, 0], coords[:, 1], s=1, alpha=0)
    for path, (x, y) in zip(paths, coords):
        thumb = Image.open(path).convert("RGB")
        thumb.thumbnail((64, 64))
        ax.add_artist(AnnotationBbox(OffsetImage(np.array(thumb)), (x, y), frameon=False))
    ax.set_title("Corpus arranged by MiDaS v2.1 depth features (UMAP)")
    ax.axis("off")
    fig.savefig(os.path.join(OUT, "umap_depth.png"), dpi=150, bbox_inches="tight")
    print("Saved umap_depth.png")


if __name__ == "__main__":
    img_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else IMG_DIR  # resolve before changing folder
    os.chdir(ROOT)  # CLIP_images/ and depth_out/ live in the project folder
    main(img_dir)
