import os
import sys
try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("Please install huggingface_hub: pip install huggingface_hub[cli]")
    sys.exit(1)

def main():
    models = [
        "Qwen/Qwen3-VL-4B-Instruct",
        "Qwen/Qwen3-4B-Instruct-2507" # Latest Qwen3 4B text model based on your input
    ]
    
    print("Starting download of Qwen models...")
    print("Models will be saved to your default Hugging Face cache (usually ~/.cache/huggingface/hub)")
    
    for model_id in models:
        print(f"\n--- Downloading {model_id} ---")
        try:
            # Download model, omitting safetensors if you prefer PyTorch bins, or vice versa. 
            # By default this gets all files.
            path = snapshot_download(repo_id=model_id)
            print(f"Successfully downloaded {model_id} to:\n{path}")
        except Exception as e:
            print(f"Error downloading {model_id}: {e}")

if __name__ == "__main__":
    main()
