import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="mateoguaman/vamos_dataset",
    repo_type="dataset",
    local_dir="/scratch3/kha053/vamos/vamos_dataset",
    max_workers=8,
    resume_download=True,
)
print("DONE ->", path)
