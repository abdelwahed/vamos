"""End-to-end demo verifier: hits the VAMOS server's endpoints on localhost
and asserts each behaves. Run on the same node as the server (see verify_demo.slurm).

Exit 0 = all checks passed; non-zero = a check failed.
"""
import sys, time, json, urllib.request, urllib.parse

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8009"

def _get(path):
    with urllib.request.urlopen(BASE + path, timeout=120) as r:
        return r.status, json.loads(r.read().decode())

def _post_form(path, fields):
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status, json.loads(r.read().decode())

def _post_json(path, obj):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode())

results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)

# 1. wait for model to load
print("waiting for /health model_loaded ...", flush=True)
loaded = False
for _ in range(120):  # up to ~10 min
    try:
        st, h = _get("/health")
        if h.get("model_loaded"):
            loaded = True
            check("health", st == 200 and h.get("model_loaded"),
                  f"cuda={h.get('cuda')} gpus={h.get('gpus')} device={h.get('device')}")
            break
    except Exception:
        pass
    time.sleep(5)
if not loaded:
    check("health", False, "model never loaded within timeout")
    print("ABORT: server/model not ready"); sys.exit(2)

# 2. dataset list
st, lst = _get("/dataset/samples")
check("dataset/samples", st == 200 and lst.get("count", 0) > 0,
      f"count={lst.get('count')}")

# 3. one sample (image + GT)
sid = lst["samples"][0]["id"]
st, s = _get(f"/dataset/sample/{sid}")
ok_sample = (st == 200 and s.get("image_base64") and s.get("text")
             and s.get("gt_subsampled_2d"))
check("dataset/sample", ok_sample,
      f"id={sid} img_b64_len={len(s.get('image_base64',''))} gt_pts={len(s.get('gt_subsampled_2d',[]))}")

# 4. predict_json on that sample
st, pred = _post_form("/predict_json", {
    "image_base64": s["image_base64"], "text_prompt": s["text"],
    "temperature": 0.1, "num_samples": 4, "max_tokens": 20,
})
trajs = pred.get("trajectories", [])
check("predict_json", st == 200 and pred.get("success") and len(trajs) > 0,
      f"success={pred.get('success')} n_traj={len(trajs)} t={pred.get('processing_time')}s err={pred.get('error_message')}")

# 5. steering instructions
st, steer = _post_json("/steering_instructions", {"instructions": "avoid people"})
check("steering_instructions", st == 200 and steer.get("success"),
      f"current={steer.get('current_instructions')!r}")

# 6. predict again with steering active (should still produce trajectories)
st, pred2 = _post_form("/predict_json", {
    "image_base64": s["image_base64"], "text_prompt": s["text"],
    "temperature": 0.1, "num_samples": 4, "max_tokens": 20,
})
check("predict_json+steering", st == 200 and pred2.get("success") and len(pred2.get("trajectories", [])) > 0,
      f"n_traj={len(pred2.get('trajectories', []))}")

n_pass = sum(1 for _, ok, _ in results if ok)
print(f"\n==== {n_pass}/{len(results)} checks passed ====", flush=True)
sys.exit(0 if n_pass == len(results) else 1)
