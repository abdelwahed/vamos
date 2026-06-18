"""
Loader / filter for the VAMOS dataset (mateoguaman/vamos_dataset).

Reads the local parquet files at DATA_DIR, categorizes each row by its
language-annotation type, optionally decodes the image to a PIL.Image, and
yields plain dicts. No `datasets`/HF dependency -- just pyarrow + Pillow.

Categories
----------
  nav_goal_only       "Navigate to x=<loc####>, y=<loc####>"   (no preference text)
  nav_with_preference goal + natural-language steering instruction  <-- steerable data
  vqa_question        COCO-QA style question (contains '?')
  narrative_or_other  Localized-Narratives / caption prompts

Each yielded sample dict has:
  category, split, text (model input), label (model target = <loc> tokens or VQA answer),
  lang_goal, goal_2d, subsampled_trajectory_2d, trajectory_2d, trajectory_3d,
  camera_params (parsed dict), curvature, horizon, image_filename,
  and image (PIL.Image) iff decode_images=True.

Usage
-----
  # iterate just the preference (steerable-language) samples, with images
  from vamos_loader import iter_samples
  for s in iter_samples(categories={"nav_with_preference"}, splits={"train"},
                        decode_images=True, limit=100):
      print(s["text"]); s["image"].save("/tmp/x.jpg")

  # CLI: dump N samples of a category to JSONL (+ a few sample images)
  python vamos_loader.py --category nav_with_preference --limit 200 \
         --out /scratch3/kha053/vamos/preference_samples.jsonl --save-images 5
"""
import os, glob, re, json, io, argparse
import pyarrow.parquet as pq

DATA_DIR = "/scratch3/kha053/vamos/vamos_dataset/data"

ALL_COLUMNS = [
    "image", "lang_goal", "text", "label", "label_list",
    "goal_2d", "subsampled_trajectory_2d", "trajectory_2d", "trajectory_3d",
    "camera_params", "curvature", "horizon",
]
TEXT_ONLY = ["text", "lang_goal", "label"]

_nav_goal_re = re.compile(r'^\s*Navigate to x=<loc\d{4}>,\s*y=<loc\d{4}>\.?\s*$')
_loc_re = re.compile(r'<loc\d{4}>')


def categorize(text, label):
    """Classify a row by its language-annotation type."""
    t = (text or "").strip()
    has_label_loc = bool(label and _loc_re.search(label))
    if _nav_goal_re.match(t):
        return "nav_goal_only"
    if t.startswith("Navigate to") and has_label_loc:
        return "nav_with_preference"
    if has_label_loc and "<loc" in t:
        return "other_loc_grounding"
    if "?" in t:
        return "vqa_question"
    return "narrative_or_other"


def _split_of(path):
    return "train" if os.path.basename(path).startswith("train-") else "validation"


def iter_samples(categories=None, splits=None, decode_images=False,
                 limit=None, data_dir=DATA_DIR):
    """Yield sample dicts matching the requested categories/splits.

    categories: set of category strings, or None for all.
    splits:     subset of {"train","validation"}, or None for both.
    decode_images: if True, attach a PIL.Image under "image"; else keep raw bytes.
    limit:      stop after this many yielded samples (None = all).
    """
    if decode_images:
        from PIL import Image
    files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    cols = ALL_COLUMNS  # need everything to build full sample
    n = 0
    for f in files:
        split = _split_of(f)
        if splits and split not in splits:
            continue
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(columns=cols, batch_size=2048):
            d = batch.to_pydict()
            for i in range(len(d["text"])):
                cat = categorize(d["text"][i], d["label"][i])
                if categories and cat not in categories:
                    continue
                img_struct = d["image"][i] or {}
                img_bytes = img_struct.get("bytes")
                sample = {
                    "category": cat,
                    "split": split,
                    "text": d["text"][i],
                    "label": d["label"][i],
                    "lang_goal": d["lang_goal"][i],
                    "goal_2d": d["goal_2d"][i],
                    "subsampled_trajectory_2d": d["subsampled_trajectory_2d"][i],
                    "trajectory_2d": d["trajectory_2d"][i],
                    "trajectory_3d": d["trajectory_3d"][i],
                    "curvature": d["curvature"][i],
                    "horizon": d["horizon"][i],
                    "image_filename": img_struct.get("path"),
                }
                try:
                    sample["camera_params"] = json.loads(d["camera_params"][i])
                except Exception:
                    sample["camera_params"] = d["camera_params"][i]
                if decode_images and img_bytes:
                    sample["image"] = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                else:
                    sample["image_bytes"] = img_bytes
                yield sample
                n += 1
                if limit and n >= limit:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="nav_with_preference",
                    help="category to filter (or 'all')")
    ap.add_argument("--split", default=None, choices=[None, "train", "validation"])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="/scratch3/kha053/vamos/preference_samples.jsonl")
    ap.add_argument("--save-images", type=int, default=0,
                    help="also save this many decoded images next to --out")
    args = ap.parse_args()

    cats = None if args.category == "all" else {args.category}
    splits = {args.split} if args.split else None
    decode = args.save_images > 0

    img_dir = os.path.splitext(args.out)[0] + "_images"
    if decode:
        os.makedirs(img_dir, exist_ok=True)

    written = saved = 0
    with open(args.out, "w") as fh:
        for s in iter_samples(categories=cats, splits=splits,
                              decode_images=decode, limit=args.limit):
            if decode and saved < args.save_images and "image" in s:
                fname = s["image_filename"] or f"{written:04d}.jpg"
                if not os.path.splitext(fname)[1]:
                    fname += ".jpg"
                s["image"].save(os.path.join(img_dir, f"{written:04d}_{fname}"))
                saved += 1
            rec = {k: v for k, v in s.items() if k not in ("image", "image_bytes")}
            fh.write(json.dumps(rec) + "\n")
            written += 1
    print(f"wrote {written} samples -> {args.out}")
    if decode:
        print(f"saved {saved} images -> {img_dir}")


if __name__ == "__main__":
    main()
