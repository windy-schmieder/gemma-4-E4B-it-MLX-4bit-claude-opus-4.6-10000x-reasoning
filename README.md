# Gemma 4B MLX Fine-Tune - Reasoning Distillation

Fine-tunes **Google Gemma 4B Instruct** on a chain-of-thought reasoning dataset using LoRA adapters via `mlx_tune`, targeting Apple Silicon Macs. The goal is to teach the model to reason step-by-step before producing a final answer.

---

## Overview

| | |
|---|---|
| **Base model** | `lmstudio-community/gemma-4-E4B-it-MLX-4bit` |
| **Dataset** | `Roman1111111/claude-opus-4.6-10000x` (9,633 samples) |
| **Method** | LoRA fine-tuning (SFT) |
| **Framework** | MLX / mlx_tune (Apple Silicon) |
| **Output** | Fused MLX model, loadable directly in LM Studio |

---

## Requirements

- Apple Silicon Mac (M1 or later)
- Python 3.10+
- Packages listed in `requirements.txt`
- A Hugging Face token ([get one here](https://huggingface.co/settings/tokens))
- ~8 GB free disk space for the model and dataset

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Configure your Hugging Face token**
```bash
cp .env.example .env
```
Then edit `.env` and set `HF_TOKEN`. Do not commit `.env`.

**3. Run bootstrap (once)**
```bash
python bootstrap.py
```
This will:
- Load your Hugging Face token from `.env`, or prompt for one if `.env` does not exist
- Download the Gemma 4B MLX model to your local HuggingFace cache
- Download the reasoning dataset

**4. (Optional) Inspect the dataset**
```bash
python inspect_datasets.py
```
Prints row counts, column names, a sample row, and basic conversation checks.

---

## Training

```bash
python train.py
```

Runs LoRA fine-tuning for one epoch. Adapter checkpoints are saved every 100 steps to `outputs/adapters/`. The final adapters are saved to `outputs/adapters/adapters.safetensors`.

### Training Config

| Parameter | Value |
|---|---|
| Quantization | 4-bit (pre-quantized MLX) |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Max sequence length | 2048 |
| Batch size | 1 (gradient accumulation steps: 2) |
| Learning rate | 2e-4 |
| LR scheduler | cosine |
| Warmup ratio | 0.03 |
| Epochs | 1 |

---

## Outputs

Training outputs are generated locally and ignored by Git.

```
outputs/
  train.jsonl
  valid.jsonl
  adapters/
    0000100_adapters.safetensors   # checkpoint @ step 100
    ...
    adapters.safetensors           # final LoRA adapters
    adapter_config.json
```

---

## Using the Fine-Tuned Model in LM Studio

After training, fuse the LoRA adapters into the base model with `mlx_lm.fuse`:

```bash
python - << 'EOF'
import importlib.util

_find_spec = importlib.util.find_spec
def _patched(name, package=None):
    if name.partition(".")[0] in {"torchvision", "torchao"}:
        return None
    return _find_spec(name, package)
importlib.util.find_spec = _patched

from mlx_lm import fuse
import sys

sys.argv = [
    "fuse",
    "--model", "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
    "--adapter-path", "./outputs/adapters",
    "--save-path", "/path/to/lmstudio/models/local/gemma-4-E4B-it-finetuned",
]
fuse.main()
EOF
```

Replace `/path/to/lmstudio/models/local/` with your LM Studio models directory (typically `~/.lmstudio/models/local/`). The fused model will appear in LM Studio under the **local** section.

> **Note:** The `torchvision` shim in the fuse script and `train.py` is a workaround for a known import conflict between `torchvision` and `mlx_tune` on Apple Silicon. It does not affect training or output quality.

---

## Project Structure

| File | Purpose |
|---|---|
| `train.py` | Main training script - loads dataset, applies LoRA, runs SFT |
| `bootstrap.py` | One-time setup - downloads model and dataset, sets up `.env` if needed |
| `inspect_datasets.py` | Sanity-checks the dataset before training |
| `.env.example` | Template for local environment variables |
| `.gitignore` | Excludes secrets, generated outputs, model artifacts, caches, and virtualenvs |
| `requirements.txt` | Python dependency list |

---

## .gitignore

This repository excludes secrets and generated model artifacts:

```
.env
outputs/
lora_adapters/
merged_model/
merged_model_mlx/
*.safetensors
*.gguf
```
