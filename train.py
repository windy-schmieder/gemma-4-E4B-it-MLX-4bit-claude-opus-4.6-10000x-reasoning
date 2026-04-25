import importlib.util


# mlx_tune pulls in optional Transformers helpers during import. This project
# only fine-tunes text with MLX, so hide broken/incompatible PyTorch extras.
_find_spec = importlib.util.find_spec
_blocked_optional_packages = {"torchvision", "torchao"}


def _find_spec_without_broken_optional_packages(name, package=None):
    root_name = name.partition(".")[0]
    if root_name in _blocked_optional_packages:
        return None
    return _find_spec(name, package)


importlib.util.find_spec = _find_spec_without_broken_optional_packages
try:
    from mlx_tune import FastLanguageModel, SFTTrainer, SFTConfig
    from mlx_tune import get_chat_template
finally:
    importlib.util.find_spec = _find_spec

from datasets import load_dataset
from huggingface_hub import hf_hub_download

MODEL_NAME = "lmstudio-community/gemma-4-E4B-it-MLX-4bit"
DATASET_NAME = "Roman1111111/claude-opus-4.6-10000x"
OUTPUT_DIR = "./outputs"
ADAPTER_DIR = "./outputs/adapters"

# Load model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=2048,
    load_in_4bit=False,  # already 4-bit quantized
)

# Add LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=8,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0.05,
)

# Apply Gemma chat template
tokenizer = get_chat_template(tokenizer, chat_template="gemma")

# Load dataset from local JSONL cache (direct load fails due to datasets version mismatch)
jsonl_path = hf_hub_download(
    repo_id=DATASET_NAME,
    filename="opus46_final.jsonl",
    repo_type="dataset",
)
ds_raw = load_dataset("json", data_files=jsonl_path, split="train")
ds_raw = ds_raw.filter(lambda r: r["messages"] and len(r["messages"]) >= 2)

def format_sample(sample):
    return {"conversations": sample["messages"]}

dataset = ds_raw.map(format_sample, remove_columns=ds_raw.column_names)
print(f"Total training samples: {len(dataset)}")
print(f"Sample conversations:\n{dataset[0]['conversations']}")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        num_train_epochs=1,
        max_seq_length=2048,
        logging_steps=10,
        save_steps=100,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
    ),
)

trainer.train()

# Save LoRA adapters
model.save_pretrained(ADAPTER_DIR)
