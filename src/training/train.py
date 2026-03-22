import json
from pathlib import Path
import sys

# Ensure repository root is on sys.path so `from src...` imports work when
# running this file directly (python src/training/train.py).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datasets import Dataset
from transformers import TrainingArguments, Trainer
from src.model.model import load_model


def load_data(path: Path):
    """Load dataset.json from an absolute Path and return a HuggingFace Dataset."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)


def train():
    # Resolve repository root relative to this file so paths work no matter the CWD.
    repo_root = Path(__file__).resolve().parents[2]

    data_path = repo_root / "data" / "processed" / "dataset.json"
    dataset = load_data(data_path)

    model, tokenizer = load_model()

    def tokenize(example):
        prompt = example["prompt"]
        answer = example["answer"]

        full_text = prompt + answer

        tokenized = tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=256
        )

        labels = tokenized["input_ids"].copy()

        prompt_tokens = tokenizer(
            prompt,
            truncation=True,
            max_length=256
        )["input_ids"]

        prompt_len = len(prompt_tokens)

        labels[:prompt_len] = [-100] * prompt_len

        tokenized["labels"] = labels

        return tokenized

    dataset = dataset.map(tokenize)

    output_dir = repo_root / "models" / "baseline_phi3"

    # Ensure output dir exists when saving later (Trainer may also create it during training)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=2,
        num_train_epochs=8,
        learning_rate=3e-5,
        fp16=True,
        logging_steps=10,
        save_steps=500
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )

    trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    train()
