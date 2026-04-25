"""
Run this once before train.py.

Downloads the model to the local Hugging Face cache and verifies the
environment. Safe to re-run; already-downloaded files are skipped.
"""

import os
import subprocess
import sys


# Step 1: Install python-dotenv if missing.
try:
    from dotenv import load_dotenv
except ImportError:
    print("Installing python-dotenv...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "python-dotenv",
            "--break-system-packages",
            "-q",
        ]
    )
    from dotenv import load_dotenv


# Step 2: Load .env if it exists, otherwise prompt for a token.
env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)
    print(".env loaded.")
else:
    print("No .env file found. Creating one now...")
    token = input(
        "Paste your Hugging Face token (get it from https://huggingface.co/settings/tokens): "
    ).strip()
    if token:
        with open(env_path, "w", encoding="utf-8") as f:
            f.write(f"HF_TOKEN={token}\n")
        os.environ["HF_TOKEN"] = token
        print(".env created and token set.")
    else:
        print("No token entered. Continuing without one; downloads may be slower.")


# Step 3: Verify HF_TOKEN is set.
token = os.environ.get("HF_TOKEN")
if token:
    print(f"HF_TOKEN is set (starts with: {token[:6]}...)")
else:
    print("Warning: HF_TOKEN not set. Downloads may be rate-limited.")


# Step 4: Pre-download Gemma 4B and the dataset.
print("\nPre-downloading lmstudio-community/gemma-4-E4B-it-MLX-4bit to local cache...")
print("This may take several minutes. Do not interrupt.\n")

try:
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id="lmstudio-community/gemma-4-E4B-it-MLX-4bit",
        token=token or None,
        ignore_patterns=["*.pt", "original/*"],
    )
    print(f"\nModel downloaded successfully to:\n  {local_dir}")
except Exception as e:
    print(f"\nModel download failed: {e}")
    print("Check your internet connection and HF_TOKEN, then re-run this script.")
    sys.exit(1)

print("\nPre-downloading Roman1111111/claude-opus-4.6-10000x dataset...")
try:
    dataset_dir = snapshot_download(
        repo_id="Roman1111111/claude-opus-4.6-10000x",
        repo_type="dataset",
        token=token or None,
    )
    print(f"Dataset downloaded successfully to:\n  {dataset_dir}")
except Exception as e:
    print(f"\nDataset download failed: {e}")
    sys.exit(1)


# Step 5: Sanity check key model files exist.
required_files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
missing = [f for f in required_files if not os.path.exists(os.path.join(local_dir, f))]
if missing:
    print(f"\nWarning: These expected files are missing from the download: {missing}")
else:
    print("All key model files verified.")

print("\n=== Setup complete. You can now safely run train.py ===")
