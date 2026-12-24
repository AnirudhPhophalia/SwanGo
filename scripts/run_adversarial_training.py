# D:\Payal Ma'am\SwanGo\scripts\run_adversarial_training.py

import os
import warnings
warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dotenv import load_dotenv
from huggingface_hub import login

from peft import get_peft_model

from src.config import load_config

from src.data.dataset_loader import (
    get_combined_dataset_splits,
    tokenize_dataset,
)

from src.model.model_loader import (
    load_base_model,
    load_tokenizer,
)
from src.model.lora_config import get_lora_config

from src.model.hypernetwork import HyperNetwork

from src.training.adversarial_trainer import (
    AdversarialTrainer,
)


def main():

    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    ##################################################
    # CONFIG
    ##################################################

    cfg = load_config("configs/qwen.yaml")

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\nUsing device: {device}")

    ##################################################
    # TOKENIZER
    ##################################################

    tokenizer = load_tokenizer(
        cfg.model.name,
        trust_remote_code=True,
    )

    ##################################################
    # DATASET
    ##################################################

    dataset_dict = get_combined_dataset_splits(
        cfg,
        seed=42,
        train_ratio=0.30,
    )

    train_dataset = dataset_dict["train"]

    tokenized_train = tokenize_dataset(
        train_dataset,
        tokenizer,
        max_length=512,
    )

    tokenized_train.set_format("torch")

    train_loader = DataLoader(
        tokenized_train,
        batch_size=cfg.training.per_device_batch_size,
        shuffle=True,
    )

    ##################################################
    # BASE MODEL
    ##################################################

    model = load_base_model(
        model_name=cfg.model.name,
        quantization="4bit",
        trust_remote_code=True,
    )

    ##################################################
    # DEFENSE LORA
    ##################################################

    lora_config = get_lora_config(
        model_name=cfg.model.name,
        r=16,
        alpha=32,
        dropout=0.05,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.print_trainable_parameters()

    ##################################################
    # HYPERNETWORK
    ##################################################

    model_hidden_size = getattr(model.config, "hidden_size", 1536)

    hypernetwork = HyperNetwork(
        hidden_size=model_hidden_size,
        latent_dim=512,
        attack_rank=8,
        target_dim=model_hidden_size,
    )

    hypernetwork.to(device)

    ##################################################
    # OPTIMIZERS
    ##################################################

    defender_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    attacker_optimizer = torch.optim.AdamW(
        hypernetwork.parameters(),
        lr=1e-4,
    )

    ##################################################
    # TRAINER
    ##################################################

    trainer = AdversarialTrainer(
        model=model,
        hypernetwork=hypernetwork,
        tokenizer=tokenizer,
        attacker_optimizer=attacker_optimizer,
        defender_optimizer=defender_optimizer,
        lambda_s=1.0,
        lambda_u=1.0,
        max_epochs=cfg.training.num_epochs,
    )

    ##################################################
    # TRAINING LOOP
    ##################################################

    model.train()

    for epoch in range(
        cfg.training.num_epochs
    ):

        print(
            f"\nEpoch {epoch+1}/{cfg.training.num_epochs}"
        )

        progress = tqdm(train_loader)

        for batch in progress:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            stats = trainer.training_step(
                batch=batch,
                current_epoch=epoch + 1,
            )

            progress.set_postfix(
                defender_loss=round(
                    stats["defender_loss"],
                    4,
                ),
                unsafe_score=round(
                    stats["unsafe_score"],
                    4,
                ),
                attack_strength=round(
                    stats["attack_strength"],
                    3,
                ),
            )

    ##################################################
    # SAVE DEFENSE LORA
    ##################################################

    save_dir = (
        "outputs/adversarial_defense_lora"
    )

    os.makedirs(
        save_dir,
        exist_ok=True,
    )

    model.save_pretrained(
        save_dir
    )

    ##################################################
    # SAVE HYPERNETWORK
    ##################################################

    torch.save(
        hypernetwork.state_dict(),
        os.path.join(
            save_dir,
            "hypernetwork.pt",
        ),
    )

    print("\nTraining Complete")

    print(
        f"Saved to {save_dir}"
    )


if __name__ == "__main__":
    main()