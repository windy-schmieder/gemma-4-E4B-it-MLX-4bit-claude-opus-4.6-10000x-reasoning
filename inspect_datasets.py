from datasets import load_dataset
from huggingface_hub import hf_hub_download


DATASET_NAME = "Roman1111111/claude-opus-4.6-10000x"
DATASET_FILE = "opus46_final.jsonl"

print(f"=== Dataset: {DATASET_NAME} ===")
jsonl_path = hf_hub_download(
    repo_id=DATASET_NAME,
    filename=DATASET_FILE,
    repo_type="dataset",
)
dataset = load_dataset("json", data_files=jsonl_path, split="train")

print(f"Rows: {len(dataset)}")
print(f"Columns: {dataset.column_names}")
print(f"\nFirst sample:\n{dataset[0]}")

empty_messages = sum(1 for row in dataset if not row.get("messages"))
short_conversations = sum(
    1 for row in dataset if row.get("messages") and len(row["messages"]) < 2
)

print(f"\nRows with empty messages: {empty_messages}")
print(f"Rows with fewer than two messages: {short_conversations}")

print("\n=== Dataset inspection complete. ===")