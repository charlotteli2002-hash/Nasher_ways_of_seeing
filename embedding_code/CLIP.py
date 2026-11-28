"""
Embed Nasher object images into a vector space with a Hugging Face CLIP model.

Setup:
    pip install torch transformers pillow pandas numpy requests

Usage:
    python CLIP.py                          # download images + build embeddings
    python CLIP.py --query "a saint holding a staff"   # text -> image search
    python CLIP.py --like CLIP_images/1998.22.13.jpg        # image -> image search

Outputs:
    CLIP_images/<object number>.jpg   images fetched via IIIF (cached; re-runs skip them)
    CLIP_out/CLIP_embeddings.npy      (N, 512) float32, L2-normalised -> dot product = cosine
    CLIP_out/CLIP_embeddings_index.csv  row i of the matrix <-> object metadata
"""

import argparse, os, re, sys, time
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project folder (one level above embedding_code)
sys.path.insert(0, ROOT)  # so data_strip.py in the project folder can be imported

from data_strip import session, DELAY  # reuse the same polite HTTP session

MODEL_ID = "openai/clip-vit-base-patch32"  # try "openai/clip-vit-large-patch14" for better quality
CSV = "nasher_objects.csv"
IMG_DIR = "CLIP_images"
OUT_DIR = "CLIP_out"
SIZE = "512,"  # IIIF size param; CLIP only needs 224px, 512 leaves headroom


def download_images(df):
    os.makedirs(IMG_DIR, exist_ok=True)
    paths = []
    for i, r in df.iterrows():
        name = re.sub(r"[^\w.-]", "_", str(r["Object number"]))
        path = os.path.join(IMG_DIR, f"{name}.jpg")
        if not os.path.exists(path):
            url = f"{r['iiif_image_service']}/full/{SIZE}/0/default.jpg"
            try:
                resp = session.get(url, timeout=60)
                resp.raise_for_status()
                Image.open(BytesIO(resp.content)).convert("RGB").save(path, "JPEG")
                print(f"downloaded {path}")
            except Exception as e:
                print(f"failed {url}: {e}")
                path = ""
            time.sleep(DELAY)
        paths.append(path)
    return paths


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_ID)
    return model, proc, device


@torch.no_grad()
def embed_images(paths, model, proc, device, batch=32):
    out = []
    for s in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[s : s + batch]]
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        out.append(model.get_image_features(**inputs).pooler_output.cpu())
        print(f"embedded {min(s + batch, len(paths))}/{len(paths)}")
    emb = torch.cat(out)
    return torch.nn.functional.normalize(emb, dim=-1).numpy().astype("float32")


@torch.no_grad()
def embed_text(text, model, proc, device):
    inputs = proc(text=[text], return_tensors="pt", padding=True).to(device)
    e = model.get_text_features(**inputs).pooler_output
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0]


def build():
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    df = df[df["iiif_image_service"].fillna("") != ""].reset_index(drop=True)
    df["local_image"] = download_images(df)
    df = df[df["local_image"] != ""].reset_index(drop=True)

    model, proc, device = load_model()
    emb = embed_images(df["local_image"].tolist(), model, proc, device)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "CLIP_embeddings.npy"), emb)
    cols = ["Object number", "Title", "Primary Maker", "Date", "Classifications", "local_image", "image_url"]
    df[cols].to_csv(os.path.join(OUT_DIR, "CLIP_embeddings_index.csv"), index=False, encoding="utf-8-sig")
    print(f"Saved {emb.shape} to {OUT_DIR}/CLIP_embeddings.npy and CLIP_embeddings_index.csv")


def search(vec, k):
    emb = np.load(os.path.join(OUT_DIR, "CLIP_embeddings.npy"))
    idx = pd.read_csv(os.path.join(OUT_DIR, "CLIP_embeddings_index.csv"), encoding="utf-8-sig")
    scores = emb @ vec
    for i in np.argsort(-scores)[:k]:
        r = idx.iloc[i]
        print(f"{scores[i]:.3f}  {r['Object number']:<15} {r['Title']}  ({r['Primary Maker']}, {r['Date']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", help="text query to search images")
    ap.add_argument("--like", help="path to an image to find similar objects")
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()
    if args.like:
        args.like = os.path.abspath(args.like)  # resolve before changing folder
    os.chdir(ROOT)  # all relative paths below are relative to the project folder

    if args.query or args.like:
        model, proc, device = load_model()
        if args.query:
            vec = embed_text(args.query, model, proc, device)
        else:
            vec = embed_images([args.like], model, proc, device)[0]
        search(vec, args.k)
    else:
        build()
