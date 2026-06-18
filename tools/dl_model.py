import os
os.environ.setdefault("HF_HOME","/scratch3/kha053/hf_cache")
from huggingface_hub import snapshot_download
for mid in ["mateoguaman/vamos"]:
    p = snapshot_download(repo_id=mid)
    print("DONE", mid, "->", p)
