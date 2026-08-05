import os
from huggingface_hub import snapshot_download

base_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(base_dir, "models", "Qwen2.5-VL-3B-Instruct")

print(f"Downloading Qwen/Qwen2.5-VL-3B-Instruct to {model_dir}...")
snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
    local_dir=model_dir,
    local_dir_use_symlinks=False
)
print("Download complete!")
