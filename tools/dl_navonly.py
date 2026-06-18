import os
os.environ.setdefault("HF_HOME","/scratch3/kha053/hf_cache")
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="mateoguaman/vamos_navigation_only")
print("DONE ->", p)
