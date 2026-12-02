"""
build_viz.py — offline pipeline for the Nasher embedding visualisations.

Turns 5 models' embeddings (.npy) + metadata (.csv) + images into the static
files the website needs:  site/data.json, site/img/sprite.<hash>.webp,
site/img/panel/*.webp, plus a checks report and config in pipeline_out/.

Usage — run from inside the "nasher data" folder (it's your git repo):
    cd "C:/Users/charl/OneDrive/Desktop/nasher data"
    python build_viz.py --data-dir . --out site --pipeline-out pipeline_out

Inputs are listed in MODELS below (one subfolder per model; depth is an .npz),
plus nasher_objects.csv for panel metadata and CLIP_images/ for the pictures.
If no sprite sheet is found, one is built from CLIP_images/.

Requires: numpy pandas pillow scikit-learn scipy umap-learn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# Columns tried (in order) to find which image each CSV row refers to.
ID_CANDIDATES = [
    "filename",
    "file_name",
    "file",
    "image",
    "image_name",
    "image_file",
    "image_path",
    "path",
    "img",
    "id",
    "object_id",
    "accession_number",
]


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    seed: int = 42
    k_neighbours: int = 5
    pca_dims: int = 50
    # Each value becomes one step on the viewer's slider
    umap_n_neighbors: tuple = (5, 10, 15, 30, 50)
    umap_default: int = 15  # slider start + the layout everything is aligned to
    umap_min_dist: float = 0.3  # higher = more spread out = less image overlap
    tsne_perplexity: tuple = (5, 15, 30, 50, 80)
    tsne_default: float = 30
    decimals: int = 4
    nudge: bool = True  # push overlapping points apart a little
    nudge_min_dist: float = 0.015  # in [0,1] layout units
    panel_size: int = 300  # px, longest side of side-panel images
    sprite_cell: int = 96  # px, only used if the sprite must be rebuilt
    sprite_match_max_err: float = (
        0.08  # mean abs pixel error allowed when matching sprite cells
    )


# --------------------------------------------------------------------------- #
# Checks report
# --------------------------------------------------------------------------- #
@dataclass
class Report:
    lines: list = field(default_factory=list)
    errors: int = 0

    def ok(self, scope, msg):
        self._add("OK   ", scope, msg)

    def warn(self, scope, msg):
        self._add("WARN ", scope, msg)

    def error(self, scope, msg):
        self.errors += 1
        self._add("ERROR", scope, msg)

    def _add(self, level, scope, msg):
        line = f"[{level}] {scope:<10} {msg}"
        self.lines.append(line)
        print(line)

    def text(self):
        return "\n".join(self.lines) + f"\n\n{self.errors} error(s)\n"


class PipelineError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def norm_key(x) -> str:
    """'CLIP_images\\1966.10.1.jpg' -> '1966.10.1'. Used to match rows, files and models.
    Only strips real image extensions, because object numbers contain dots."""
    name = str(x).replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem, dot, ext = name.rpartition(".")
    if dot and "." + ext.lower() in IMAGE_EXTS:
        name = stem
    return name.lower()


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", s.lower()).strip("_")


def find_id_column(df: pd.DataFrame, image_keys: set) -> str:
    """Pick the CSV column whose values best match the image filenames."""
    best, best_hits = None, 0
    cols = [c for c in ID_CANDIDATES if c in df.columns] + [
        c for c in df.columns if c not in ID_CANDIDATES
    ]
    for c in cols:
        hits = df[c].astype(str).map(norm_key).isin(image_keys).sum()
        if hits > best_hits:
            best, best_hits = c, hits
    if best is None or best_hits == 0:
        raise PipelineError("no CSV column matches the image filenames")
    return best


# --------------------------------------------------------------------------- #
# 0. Find the input files
# --------------------------------------------------------------------------- #
# Where each model's files live inside the "nasher data" folder.
# "id_col" = the column in that CSV saying which image each embedding row is.
MODELS = {
    "clip": {
        "emb": "CLIP_out/CLIP_embeddings.npy",
        "csv": "CLIP_out/CLIP_embeddings_index.csv",
        "id_col": "Object number",
    },
    "dinov2": {
        "emb": "dinov2_output/embeddings.npy",
        "csv": "dinov2_output/metadata.csv",
        "id_col": "filename",
    },
    "vit": {
        "emb": "vit_output/embeddings.npy",
        "csv": "vit_output/metadata.csv",
        "id_col": "filename",
    },
    "hsv": {
        "emb": "hsv_output/hsv_embeddings.npy",
        "csv": "hsv_output/metadata.csv",
        "id_col": "filename",
    },
    # depth is an .npz with three feature blocks; ids are stored inside it
    "depth": {
        "emb": "depth_out/embeddings.npz",
        "csv": "depth_out/metadata.csv",
        "id_col": "id",
        "npz_blocks": ["grid", "hist", "stats"],
        "npz_ids": "ids",
    },
}
# Museum metadata shown in the click panel, joined on object number.
OBJECTS_CSV = "nasher_objects.csv"
OBJECTS_ID_COL = "Object number"
PANEL_FIELDS = [
    "Title",
    "Primary Maker",
    "Date",
    "Medium",
    "Classifications",
    "Dimensions",
    "Credit Line",
    "Collections",
    "On View",
    "Object number",
    "image_url",
]


def load_embedding(data_dir: Path, spec: dict):
    """Return (X, keys_from_file_or_None). Handles .npy and the depth .npz."""
    path = data_dir / spec["emb"]
    if not path.exists():
        raise PipelineError(f"missing file: {path}")
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        blocks = []
        for b in spec["npz_blocks"]:
            B = z[b].astype(np.float64)
            # standardise each block so no block dominates because of its units,
            # then weight by 1/sqrt(dims) so each block counts equally overall
            B = (B - B.mean(0)) / (B.std(0) + 1e-8)
            blocks.append(B / np.sqrt(B.shape[1]))
        keys = (
            [norm_key(k) for k in z[spec["npz_ids"]]] if spec.get("npz_ids") else None
        )
        return np.hstack(blocks), keys
    return np.load(path, allow_pickle=False), None


def discover_inputs(data_dir: Path, image_dir_name: str = "CLIP_images"):
    for m, spec in MODELS.items():
        for k in ("emb", "csv"):
            if not (data_dir / spec[k]).exists():
                raise PipelineError(f"{m}: missing {spec[k]}")
    image_dir = data_dir / image_dir_name
    if not image_dir.is_dir():
        raise PipelineError(f"image folder not found: {image_dir}")
    sprites = sorted(data_dir.rglob("*sprite*.png")) + sorted(
        data_dir.rglob("*sprite*.jpg")
    )
    sprites = [s for s in sprites if "site" not in s.parts]
    return MODELS, image_dir, (sprites[0] if sprites else None)


# --------------------------------------------------------------------------- #
# 1-4. The per-model function: checks, preprocessing, layouts, neighbours
# --------------------------------------------------------------------------- #
def process_model(
    name: str,
    data_dir: Path,
    spec: dict,
    image_files: dict,
    ref_keys: list | None,
    params: Params,
    report: Report,
) -> dict:
    """
    Run the whole per-model workflow for one model.

    image_files : {normalised key -> image Path} from the image folder
    ref_keys    : the reference image order (None for the reference model itself)

    Returns a dict with keys, metadata, unaligned UMAP/t-SNE layouts,
    top-k neighbours (indices + cosine scores) and quality scores, all in
    reference order.
    """
    import umap  # imported here so the module loads fast for --help

    # ---- Stage 1: load + check -------------------------------------------
    X, file_keys = load_embedding(data_dir, spec)
    meta = pd.read_csv(data_dir / spec["csv"], dtype=str)

    if X.ndim != 2:
        raise PipelineError(f"{name}: embedding must be 2D, got shape {X.shape}")
    n, d = X.shape
    report.ok(name, f"embeddings {X.shape}, dtype {X.dtype}")

    if len(meta) != n:
        raise PipelineError(f"{name}: {n} embedding rows but {len(meta)} CSV rows")
    report.ok(name, f"metadata rows match ({n})")

    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():
        raise PipelineError(
            f"{name}: {bad.sum()} rows contain NaN/inf (rows {np.where(bad)[0][:10].tolist()})"
        )
    norms = np.linalg.norm(X, axis=1)
    if (norms < 1e-8).any():
        raise PipelineError(f"{name}: {(norms < 1e-8).sum()} all-zero rows")
    report.ok(name, "no NaN/inf/zero rows")

    id_col = (
        spec.get("id_col")
        if spec.get("id_col") in meta.columns
        else find_id_column(meta, set(image_files))
    )
    keys = meta[id_col].astype(str).map(norm_key).tolist()
    report.ok(name, f"using CSV column '{id_col}' as image id")
    if file_keys is not None and file_keys != keys:
        raise PipelineError(
            f"{name}: ids stored inside {spec['emb']} don't match {spec['csv']} row order"
        )

    dup_keys = pd.Series(keys)[pd.Series(keys).duplicated()].unique().tolist()
    if dup_keys:
        raise PipelineError(f"{name}: duplicate image ids in CSV: {dup_keys[:10]}")

    missing = [k for k in keys if k not in image_files]
    if missing:
        raise PipelineError(
            f"{name}: {len(missing)} rows have no image in the folder, e.g. {missing[:5]}"
        )
    report.ok(name, "every row has an image file")

    Xn = X.astype(np.float64) / norms[:, None]
    _, first_idx, counts = np.unique(
        np.round(Xn, 5), axis=0, return_index=True, return_counts=True
    )
    if (counts > 1).any():
        _, inverse = np.unique(np.round(Xn, 5), axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        groups = [
            [keys[i] for i in np.where(inverse == g)[0]]
            for g in np.where(counts > 1)[0]
        ]
        report.warn(
            name,
            f"{len(groups)} groups of identical embeddings (same picture?): {groups}",
        )

    # Reorder to reference order so row i means the same image in every model
    if ref_keys is not None:
        if set(keys) != set(ref_keys):
            only_here = sorted(set(keys) - set(ref_keys))[:5]
            only_ref = sorted(set(ref_keys) - set(keys))[:5]
            raise PipelineError(
                f"{name}: image set differs from reference "
                f"(only here: {only_here}, only in reference: {only_ref})"
            )
        pos = {k: i for i, k in enumerate(keys)}
        order = np.array([pos[k] for k in ref_keys])
        if not np.array_equal(order, np.arange(n)):
            report.warn(
                name, "row order differed from reference — reordered by image id"
            )
        Xn, meta, keys = (
            Xn[order],
            meta.iloc[order].reset_index(drop=True),
            list(ref_keys),
        )
    report.ok(name, "row order aligned")

    # ---- Stage 2: preprocess ------------------------------------------------
    k_pca = min(params.pca_dims, n - 1, d)
    Xp = PCA(n_components=k_pca, random_state=params.seed).fit_transform(Xn)

    # ---- Stage 3: layouts ---------------------------------------------------
    # One layout per slider level. Values too large for n are capped (duplicates dropped).
    levels = {
        "umap": sorted({int(min(v, n - 1)) for v in params.umap_n_neighbors}),
        "tsne": sorted(
            {float(f"{min(p, (n - 1) / 3 - 1):.3g}") for p in params.tsne_perplexity}
        ),
    }
    layouts = {}
    for v in levels["umap"]:
        layouts[f"umap_{v:g}"] = umap.UMAP(
            n_neighbors=v,
            min_dist=params.umap_min_dist,
            metric="cosine",
            random_state=params.seed,
        ).fit_transform(Xn)
    for p in levels["tsne"]:
        layouts[f"tsne_{p:g}"] = TSNE(
            n_components=2, perplexity=p, init="pca", random_state=params.seed
        ).fit_transform(Xp)

    quality = {
        f"{k}_trustworthiness": round(
            float(
                trustworthiness(Xn, Y, n_neighbors=params.k_neighbours, metric="cosine")
            ),
            3,
        )
        for k, Y in layouts.items()
    }
    report.ok(
        name,
        f"{len(layouts)} layouts done (PCA {k_pca}d for t-SNE; n_neighbors {levels['umap']}, "
        f"perplexity {levels['tsne']}); {quality}",
    )

    # ---- Stage 4: nearest neighbours in the FULL embedding space ------------
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    nn_idx = np.argsort(-S, axis=1)[:, : params.k_neighbours]
    nn_score = np.take_along_axis(S, nn_idx, axis=1)
    report.ok(
        name,
        f"top-{params.k_neighbours} neighbours (median cosine of 1st neighbour "
        f"{np.median(nn_score[:, 0]):.3f})",
    )

    return {
        "name": name,
        "keys": keys,
        "meta": meta,
        "id_col": id_col,
        "dim": d,
        "layouts": layouts,
        "levels": levels,
        "nn_idx": nn_idx,
        "nn_score": nn_score,
        "quality": quality,
    }


# --------------------------------------------------------------------------- #
# Stage 3 (cont.): align, rescale, nudge
# --------------------------------------------------------------------------- #
def _standardise(Y):
    Y = Y - Y.mean(axis=0)
    return Y / np.linalg.norm(Y)


def align_to(Y, ref):
    """Rotate/reflect Y to best match ref (shape only, no distortion)."""
    A, B = _standardise(Y), _standardise(ref)
    R, _ = orthogonal_procrustes(A, B)
    return A @ R


def to_unit_square(Y, pad=0.02):
    """Scale uniformly into [pad, 1-pad], keeping aspect ratio, centred."""
    Y = Y - Y.min(axis=0)
    Y = Y / Y.max()
    Y = Y + (1 - Y.max(axis=0)) / 2
    return pad + Y * (1 - 2 * pad)


def nudge(Y, min_dist, iters=80):
    """Gently push apart points closer than min_dist (helps image overlap)."""
    # Identical images sit on exactly the same spot, which gives no direction
    # to push in (and a divide by zero). A tiny fixed jitter separates them first.
    Y = Y + np.random.default_rng(0).normal(scale=min_dist * 1e-3, size=Y.shape)
    for _ in range(iters):
        diff = Y[:, None, :] - Y[None, :, :]
        dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-9) + np.eye(len(Y))
        push = np.clip(min_dist - dist, 0, None)
        np.fill_diagonal(push, 0)
        if push.max() < 1e-6:
            break
        Y += 0.5 * ((push / dist)[..., None] * diff).sum(axis=1)
    return to_unit_square(Y)


# --------------------------------------------------------------------------- #
# Stage 5: images
# --------------------------------------------------------------------------- #
def _fit_in_cell(img: Image.Image, cell: int, bg=(255, 255, 255)) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((cell, cell), Image.LANCZOS)
    canvas = Image.new("RGB", (cell, cell), bg)
    canvas.paste(img, ((cell - img.width) // 2, (cell - img.height) // 2))
    return canvas


def _signature(img: Image.Image) -> np.ndarray:
    return (
        np.asarray(
            img.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32
        ).ravel()
        / 255
    )


def map_sprite(
    sprite_path: Path, keys: list, image_files: dict, report: Report, params: Params
):
    """
    Check the existing sprite against the source images and work out which cell
    holds which image (the sprite need not be in the same order as the CSV).
    Returns sprite info dict, or None if it can't be matched reliably.
    """
    n = len(keys)
    sprite = Image.open(sprite_path).convert("RGB")
    cols = math.ceil(math.sqrt(n))
    cell = sprite.width // cols
    rows = sprite.height // cell
    if cols * cell != sprite.width or rows * cols < n:
        report.warn(
            "sprite",
            f"{sprite.width}x{sprite.height} doesn't look like a {cols}-column grid — rebuilding",
        )
        return None

    cells = [
        sprite.crop(
            (
                (i % cols) * cell,
                (i // cols) * cell,
                (i % cols + 1) * cell,
                (i // cols + 1) * cell,
            )
        )
        for i in range(rows * cols)
    ]
    cell_sig = np.stack([_signature(c) for c in cells])
    img_sig = np.stack(
        [_signature(_fit_in_cell(Image.open(image_files[k]), cell)) for k in keys]
    )

    cost = np.abs(img_sig[:, None, :] - cell_sig[None, :, :]).mean(
        axis=-1
    )  # (n images, n cells)
    img_i, cell_j = linear_sum_assignment(cost)
    err = cost[img_i, cell_j]
    in_order = np.mean(cell_j == np.arange(n))
    report.ok(
        "sprite",
        f"{cols}x{rows} grid of {cell}px cells; {in_order:.0%} of images are in CSV order; "
        f"match error median {np.median(err):.3f}, worst {err.max():.3f}",
    )
    if err.max() > params.sprite_match_max_err:
        worst = [keys[i] for i in np.argsort(-err)[:5]]
        report.warn(
            "sprite",
            f"some cells don't match any image well (e.g. {worst}) — rebuilding sprite",
        )
        return None
    return {"image": sprite, "cell": cell, "cols": cols, "index": cell_j.tolist()}


def build_sprite(keys, image_files, cell):
    cols = math.ceil(math.sqrt(len(keys)))
    rows = math.ceil(len(keys) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    for i, k in enumerate(keys):
        sheet.paste(
            _fit_in_cell(Image.open(image_files[k]), cell),
            ((i % cols) * cell, (i // cols) * cell),
        )
    return {"image": sheet, "cell": cell, "cols": cols, "index": list(range(len(keys)))}


def write_hashed_webp(img: Image.Image, folder: Path, stem: str, quality=85) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{stem}.tmp.webp"
    img.save(tmp, "WEBP", quality=quality)
    h = hashlib.md5(tmp.read_bytes()).hexdigest()[:8]
    out = folder / f"{stem}.{h}.webp"
    for old in folder.glob(f"{stem}.*.webp"):
        if old != tmp:
            old.unlink()
    tmp.rename(out)
    return out.name


# --------------------------------------------------------------------------- #
# Driver: run every model, align, export
# --------------------------------------------------------------------------- #
def run_all(
    data_dir: Path,
    site_dir: Path,
    pipeline_out: Path,
    params: Params,
    reference: str | None = None,
    image_dir_name: str = "CLIP_images",
):
    report = Report()
    models, image_dir, sprite_path = discover_inputs(data_dir, image_dir_name)
    for m, f in models.items():
        report.ok("inputs", f"{m}: {f['emb']} + {f['csv']}")

    image_files = {
        norm_key(p): p
        for p in sorted(image_dir.iterdir())
        if p.suffix.lower() in IMAGE_EXTS
    }
    report.ok("inputs", f"{len(image_files)} images in {image_dir.name}/")

    # Reference model: given, else one with 'clip' in the name, else the first
    ref = reference or next((m for m in models if "clip" in m), next(iter(models)))
    order = [ref] + [m for m in models if m != ref]
    report.ok("inputs", f"reference model: {ref}")

    results, ref_keys = {}, None
    for m in order:
        res = process_model(
            m, data_dir, models[m], image_files, ref_keys, params, report
        )
        ref_keys = ref_keys or res["keys"]
        results[m] = res

    if len(image_files) != len(ref_keys):
        report.warn(
            "inputs", f"{len(image_files)} images in folder vs {len(ref_keys)} embedded"
        )
    unused = set(image_files) - set(ref_keys)
    if unused:
        report.warn(
            "inputs",
            f"{len(unused)} images in the folder aren't in the CSVs (ignored), e.g. {sorted(unused)[:5]}",
        )

    # Slider levels (same n for every model, so the reference's levels hold for all)
    levels = results[ref]["levels"]
    defaults = {"umap": params.umap_default, "tsne": params.tsne_default}
    level_info = {
        method: {
            "param": {"umap": "n_neighbors", "tsne": "perplexity"}[method],
            "values": vals,
            "default": int(np.argmin([abs(v - defaults[method]) for v in vals])),
        }
        for method, vals in levels.items()
    }

    # Align every layout to the reference model's default UMAP, then rescale (+ nudge)
    ref_name = f"umap_{levels['umap'][level_info['umap']['default']]:g}"
    ref_layout = results[ref]["layouts"][ref_name]
    layouts = {}
    for m in order:
        for method, Y in results[m]["layouts"].items():
            Y = to_unit_square(align_to(Y, ref_layout))
            if params.nudge:
                Y = nudge(Y, params.nudge_min_dist)
            if not np.isfinite(Y).all():
                raise PipelineError(
                    f"{m}_{method}: layout contains NaN/inf coordinates"
                )
            layouts[f"{m}_{method}"] = np.round(Y, params.decimals).tolist()
    report.ok(
        "layouts",
        f"{len(layouts)} layouts aligned to {ref}_{ref_name} and scaled to [0,1]",
    )

    # Cross-model neighbour agreement per image (mean pairwise Jaccard of top-k sets)
    sets = [[set(r) for r in results[m]["nn_idx"]] for m in order]
    n = len(ref_keys)
    agreement = []
    for i in range(n):
        pairs = [
            len(a[i] & b[i]) / len(a[i] | b[i])
            for x, a in enumerate(sets)
            for b in sets[x + 1 :]
        ]
        agreement.append(round(float(np.mean(pairs)), 3) if pairs else None)

    # Sprite: reuse the existing one if it matches, else rebuild in reference order
    sprite = (
        map_sprite(sprite_path, ref_keys, image_files, report, params)
        if sprite_path
        else None
    )
    if sprite is None:
        sprite = build_sprite(ref_keys, image_files, params.sprite_cell)
        report.ok("sprite", f"built new sprite, {sprite['cell']}px cells")
    sprite_name = write_hashed_webp(sprite["image"], site_dir / "img", "sprite")

    # Panel images
    panel_dir = site_dir / "img" / "panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    panel_names = []
    for i, k in enumerate(ref_keys):
        img = Image.open(image_files[k]).convert("RGB")
        img.thumbnail((params.panel_size, params.panel_size), Image.LANCZOS)
        fname = f"{i:03d}_{slug(k)[:40]}.webp"
        img.save(panel_dir / fname, "WEBP", quality=85)
        panel_names.append(fname)
    report.ok("images", f"{len(panel_names)} panel images written")

    # Museum metadata from nasher_objects.csv, joined on object number
    objects = pd.read_csv(data_dir / OBJECTS_CSV, dtype=str)
    okeys = objects[OBJECTS_ID_COL].astype(str).map(norm_key)
    if okeys.duplicated().any():
        raise PipelineError(
            f"duplicate object numbers in {OBJECTS_CSV}: {okeys[okeys.duplicated()].tolist()[:5]}"
        )
    objects.index = okeys
    no_meta = [k for k in ref_keys if k not in objects.index]
    if no_meta:
        raise PipelineError(
            f"{len(no_meta)} embedded images have no row in {OBJECTS_CSV}: {no_meta[:5]}"
        )
    no_image = sorted(set(objects.index) - set(ref_keys))
    if no_image:
        report.warn(
            "metadata",
            f"{len(no_image)} objects in {OBJECTS_CSV} have no image/embedding (left out): {no_image}",
        )
    fields = [c for c in PANEL_FIELDS if c in objects.columns]
    missing_fields = [c for c in PANEL_FIELDS if c not in objects.columns]
    if missing_fields:
        report.warn("metadata", f"columns not found, skipped: {missing_fields}")
    meta_df = objects.loc[ref_keys, fields].reset_index(drop=True)
    meta_records = json.loads(meta_df.to_json(orient="records"))  # NaN -> null
    report.ok("metadata", f"{len(fields)} fields per object from {OBJECTS_CSV}")

    s_cols, s_cell = sprite["cols"], sprite["cell"]
    data = {
        "models": order,
        "methods": ["umap", "tsne"],
        "levels": level_info,  # per method: slider param name, values, default index
        "reference": ref,
        "sprite": {
            "file": f"img/{sprite_name}",
            "cell": s_cell,
            "cols": s_cols,
            "width": sprite["image"].width,
            "height": sprite["image"].height,
        },
        "images": [
            {
                "i": i,
                "key": k,
                "sprite": [
                    (sprite["index"][i] % s_cols) * s_cell,
                    (sprite["index"][i] // s_cols) * s_cell,
                ],
                "panel": f"img/panel/{panel_names[i]}",
                "agreement": agreement[i],
                "meta": meta_records[i],
            }
            for i, k in enumerate(ref_keys)
        ],
        "layouts": layouts,
        "neighbours": {
            m: [
                [
                    [int(j), round(float(s), 3)]
                    for j, s in zip(results[m]["nn_idx"][i], results[m]["nn_score"][i])
                ]
                for i in range(n)
            ]
            for m in order
        },
        "quality": {m: results[m]["quality"] for m in order},
    }
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "data.json").write_text(
        json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )
    report.ok(
        "export",
        f"site/data.json ({(site_dir / 'data.json').stat().st_size / 1024:.0f} KB)",
    )

    # Reproducibility record + checks report
    pipeline_out.mkdir(parents=True, exist_ok=True)
    import sklearn, umap, scipy

    config = {
        "params": asdict(params),
        "reference": ref,
        "inputs": {
            m: {
                "emb": models[m]["emb"],
                "csv": models[m]["csv"],
                "dim": results[m]["dim"],
                "id_col": results[m]["id_col"],
            }
            for m in order
        },
        "versions": {
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "umap-learn": umap.__version__,
            "scipy": scipy.__version__,
        },
    }
    (pipeline_out / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (pipeline_out / "checks_report.txt").write_text(report.text(), encoding="utf-8")
    print(
        f"\nDone. {report.errors} error(s). Report: {pipeline_out / 'checks_report.txt'}"
    )
    return data


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument(
        "--out", default="site", type=Path, help="website folder to write into"
    )
    ap.add_argument("--pipeline-out", default="pipeline_out", type=Path)
    ap.add_argument(
        "--reference",
        default=None,
        help="model name to align everything to (default: CLIP)",
    )
    ap.add_argument("--images", default="CLIP_images", help="name of the image folder")
    ap.add_argument("--no-nudge", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    params = Params(seed=a.seed, nudge=not a.no_nudge)
    try:
        run_all(a.data_dir, a.out, a.pipeline_out, params, a.reference, a.images)
    except PipelineError as e:
        raise SystemExit(f"\n[STOPPED] {e}")


if __name__ == "__main__":
    main()
