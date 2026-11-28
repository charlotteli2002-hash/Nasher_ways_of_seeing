"""
Harvest Nasher Museum eMuseum data via its IIIF Presentation v2 API.

Usage:
    pip install requests
    python nasher_iiif_scraper.py                 # on-view works (default filter)
    python nasher_iiif_scraper.py --all           # try the whole collection (no filter)
    python nasher_iiif_scraper.py --images        # also download images

Outputs:
    nasher_objects.csv   one row per object, metadata flattened into columns
    manifests/           raw manifest JSON (so you can re-parse without re-downloading)
    images/              (optional) one JPEG per object
"""

import argparse, csv, json, os, re, time
import requests

BASE = "https://emuseum.nasher.duke.edu/apis/iiif/presentation/v2/collection/module/objects"
DELAY = 1.0  # seconds between requests -- be polite
session = requests.Session()
session.headers["User-Agent"] = "Duke DH research (contact: xl566@duke.edu)"


def get_json(url):
    for attempt in range(3):
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            time.sleep(DELAY)
            return r.json()
        except Exception as e:
            print(f"  retry {attempt + 1} for {url}: {e}")
            time.sleep(5)
    return None


def collect_manifest_urls(url, seen=None):
    """Walk the collection tree (collections -> page collections -> manifests)."""
    seen = seen or set()
    if url in seen:
        return []
    seen.add(url)
    data = get_json(url)
    if not data:
        return []
    urls = [m["@id"] for m in data.get("manifests", [])]
    for sub in data.get("collections", []):
        print(f"Reading {sub.get('label', sub['@id'])}")
        urls += collect_manifest_urls(sub["@id"], seen)
    # some servers paginate with "next" instead of sub-collections
    if data.get("next"):
        urls += collect_manifest_urls(data["next"], seen)
    return urls


def text(v):
    """IIIF values can be strings, lists, or {'@value': ...} dicts."""
    if v is None:
        return ""
    if isinstance(v, str):
        return re.sub(r"<[^>]+>", "", v).strip()  # strip HTML tags
    if isinstance(v, dict):
        return text(v.get("@value", ""))
    if isinstance(v, list):
        return " | ".join(text(x) for x in v if text(x))
    return str(v)


def parse_manifest(m):
    row = {
        "manifest_id": m.get("@id", ""),
        "label": text(m.get("label")),
        "description": text(m.get("description")),
        "attribution": text(m.get("attribution")),
        "license": text(m.get("license")),
        "related": text(
            m.get("related", {}).get("@id")
            if isinstance(m.get("related"), dict)
            else m.get("related")
        ),
    }
    for entry in m.get("metadata", []):
        key = text(entry.get("label"))
        if key:
            row[key] = text(entry.get("value"))
    # first image
    try:
        res = m["sequences"][0]["canvases"][0]["images"][0]["resource"]
        row["image_url"] = res.get("@id", "")
        svc = res.get("service", {})
        if isinstance(svc, list):
            svc = svc[0] if svc else {}
        row["iiif_image_service"] = svc.get("@id", "")
        row["image_count"] = len(m["sequences"][0]["canvases"])
    except (KeyError, IndexError, TypeError):
        row["image_url"] = row["iiif_image_service"] = ""
        row["image_count"] = 0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="drop the on-view filter")
    ap.add_argument("--images", action="store_true", help="download images")
    ap.add_argument(
        "--size",
        default="1000,",
        help="IIIF size for image download, e.g. 1000, or full",
    )
    args = ap.parse_args()

    start = BASE if args.all else BASE + "?filter=onview%3Atrue"
    os.makedirs("manifests", exist_ok=True)

    print("Collecting manifest list...")
    manifest_urls = list(dict.fromkeys(collect_manifest_urls(start)))
    print(f"Found {len(manifest_urls)} manifests")

    rows = []
    for i, url in enumerate(manifest_urls, 1):
        fname = os.path.join(
            "manifests", re.sub(r"[^\w.-]", "_", url.split("/apis/")[-1]) + ".json"
        )
        if os.path.exists(fname):  # resume support
            m = json.load(open(fname, encoding="utf-8"))
        else:
            m = get_json(url)
            if not m:
                continue
            json.dump(
                m, open(fname, "w", encoding="utf-8"), ensure_ascii=False, indent=1
            )
        row = parse_manifest(m)
        rows.append(row)
        print(f"[{i}/{len(manifest_urls)}] {row['label'][:60]}")

        if args.images and row["iiif_image_service"]:
            os.makedirs("images", exist_ok=True)
            img_path = os.path.join("images", f"{i:05d}.jpg")
            row["local_image"] = img_path
            if not os.path.exists(img_path):
                img_url = f"{row['iiif_image_service']}/full/{args.size}/0/default.jpg"
                r = session.get(img_url, timeout=60)
                if r.ok:
                    open(img_path, "wb").write(r.content)
                time.sleep(DELAY)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open("nasher_objects.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to nasher_objects.csv")


if __name__ == "__main__":
    main()
