import io, textwrap, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vamos_loader import iter_samples

def grab(cat, n, split="train"):
    return list(iter_samples(categories={cat}, splits={split},
                             decode_images=True, limit=n))

def draw(ax, s):
    ax.imshow(s["image"])
    traj = s.get("trajectory_2d") or []
    if traj:
        xs=[p[0] for p in traj]; ys=[p[1] for p in traj]
        ax.plot(xs, ys, '-', color='cyan', lw=2, alpha=0.85)   # full path
    sub = s.get("subsampled_trajectory_2d") or []
    if sub:
        xs=[p[0] for p in sub]; ys=[p[1] for p in sub]
        ax.plot(xs, ys, 'o', color='yellow', ms=7, mec='black')  # 5 waypoints model predicts
    g = s.get("goal_2d")
    if g: ax.plot(g[0], g[1], '*', color='red', ms=20, mec='black')  # goal
    ax.set_xticks([]); ax.set_yticks([])
    cap = textwrap.fill(s["text"], 60)
    ax.set_title(cap, fontsize=8)

# 6 preference samples (the steerable language) + 1 plain nav for contrast
pref = grab("nav_with_preference", 8)
fig, axes = plt.subplots(2, 4, figsize=(22, 9))
for ax, s in zip(axes.ravel(), pref):
    draw(ax, s)
fig.suptitle("VAMOS nav_with_preference  |  cyan=full traj, yellow=5 waypoints (model target), red★=goal",
             fontsize=12)
fig.tight_layout(rect=[0,0,1,0.97])
fig.savefig("/scratch3/kha053/vamos/viz_preference.png", dpi=85)
print("saved viz_preference.png")

# one panel per category to show the language variety
cats = ["nav_goal_only","nav_with_preference","vqa_question","narrative_or_other"]
fig2, axes2 = plt.subplots(1, 4, figsize=(22, 6))
for ax, c in zip(axes2, cats):
    s = grab(c, 1)[0]
    draw(ax, s)
    ax.set_title(f"[{c}]\n"+textwrap.fill(s['text'],55), fontsize=8)
fig2.suptitle("One sample per language category", fontsize=12)
fig2.tight_layout(rect=[0,0,1,0.95])
fig2.savefig("/scratch3/kha053/vamos/viz_categories.png", dpi=85)
print("saved viz_categories.png")
