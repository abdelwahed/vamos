"""Extract a curated set of VALIDATION samples for the web demo dropdown.
Writes /scratch3/kha053/vamos/demo_samples/{samples.json, imgs/*.jpg}.
Only navigation categories (they have a ground-truth trajectory)."""
import os, json, io
from vamos_loader import iter_samples

OUT = "/scratch3/kha053/vamos/demo_samples"
IMG = os.path.join(OUT, "imgs")
os.makedirs(IMG, exist_ok=True)

PLAN = [("nav_with_preference", 90), ("nav_goal_only", 60)]
records = []
idx = 0
for cat, n in PLAN:
    got = 0
    for s in iter_samples(categories={cat}, splits={"validation"},
                          decode_images=True, limit=n):
        img = s["image"]
        w, h = img.size
        fn = f"{idx:04d}.jpg"
        img.save(os.path.join(IMG, fn), quality=88)
        records.append({
            "id": idx,
            "category": cat,
            "text": s["text"],                                  # model input (goal + preference)
            "lang_goal": s["lang_goal"],
            "goal_2d": s["goal_2d"],                             # [x,y] destination px
            "gt_subsampled_2d": s["subsampled_trajectory_2d"],  # 5 GT waypoints (model target)
            "gt_full_2d": s["trajectory_2d"],                   # full GT path
            "width": w, "height": h,
            "image_file": fn,
        })
        idx += 1
        got += 1
    print(f"{cat}: collected {got}")

with open(os.path.join(OUT, "samples.json"), "w") as f:
    json.dump(records, f)
print(f"wrote {len(records)} samples -> {OUT}/samples.json")
