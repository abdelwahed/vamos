"""Headless smoke test for the VAMOS model (no plt.show; saves a PNG)."""
import os, time, sys
os.environ.setdefault("HF_HOME", "/scratch3/kha053/hf_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, "/scratch3/kha053/vamos/vamos")
from vamos_demo import load_vamos_model, generate_trajectories

MODEL = "mateoguaman/vamos"
IMG = "/scratch3/kha053/vamos/vamos/test_images/texas_person.jpg"
PROMPT = ('Navigate to x=<loc0444>, y=<loc0526>. Make a sharp right arc to avoid '
          'the people in front. Move along that arc towards the goal keeping the '
          'people to the left of you.')

print("loading model...")
t0 = time.time()
model, processor, device = load_vamos_model(MODEL, use_fp32=False)
assert model is not None, "model failed to load"
print(f"loaded in {time.time()-t0:.1f}s on {device}")

img = Image.open(IMG).convert("RGB")
t0 = time.time()
trajs, texts, err = generate_trajectories(model, processor, img, PROMPT,
                                          temperature=0.05, num_samples=8, device=device)
dt = time.time() - t0
print(f"inference: {dt:.2f}s  | trajectories: {len(trajs)}  | err: {err}")
for i, t in enumerate(texts[:3]):
    print(f"  gen[{i}]: {t!r}")

# save overlay
fig, ax = plt.subplots(figsize=(10, 6))
ax.imshow(img)
for i, tr in enumerate(trajs):
    a = np.array(tr)
    if a.ndim == 2 and a.shape[1] >= 2:
        ax.plot(a[:, 0], a[:, 1], 'o-', lw=2, ms=4, alpha=0.7)
ax.set_title("VAMOS prediction\n" + PROMPT[:80], fontsize=8)
ax.axis("off")
out = "/scratch3/kha053/vamos/test_vamos_output.png"
fig.savefig(out, dpi=90, bbox_inches="tight")
print("saved", out)
print("OK" if trajs else "NO TRAJECTORIES")
