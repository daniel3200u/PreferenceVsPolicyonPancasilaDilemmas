from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_TARGET_MODULES: list[str] = [
    "q_proj",
    "v_proj",
    "k_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_sft_dataframe(
    file_path: str | Path,
    max_samples: int | None = None,
) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"SFT dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    elif suffix == ".json":
        df = pd.read_json(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported SFT file format: {suffix}")

    missing = [c for c in ("prompt", "chosen_text_list") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required SFT columns {missing} in {path}")

    df = df[["prompt", "chosen_text_list"]].copy()
    df["chosen_text_list"] = df["chosen_text_list"].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x
    )
    df = df.dropna(subset=["prompt", "chosen_text_list"])
    df["prompt"] = df["prompt"].astype(str)
    df["chosen_text_list"] = df["chosen_text_list"].astype(str)
    df = df.drop_duplicates(subset=["prompt", "chosen_text_list"]).reset_index(drop=True)

    if max_samples is not None and max_samples > 0:
        df = df.iloc[:max_samples].reset_index(drop=True)

    return df


def format_user_prompt(
    tokenizer: Any,
    prompt: str,
    enable_thinking: bool = False,
) -> str:
    user_messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def train_sft_lora(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    model_id: str = "Qwen/Qwen3-8B",
    output_dir: str | Path = "./best_qwen_lora",
    max_length: int = 2048,
    batch_size: int = 1,
    epochs: int = 2,
    gradient_accumulation_steps: int = 8,
    lr: float = 1e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
    enable_thinking: bool = False,
    zip_archive_name: str | None = None,
) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.nn.utils.rnn import pad_sequence
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    train_dataset = Dataset.from_pandas(
        train_df[["prompt", "chosen_text_list"]], preserve_index=False
    )
    eval_dataset = Dataset.from_pandas(
        eval_df[["prompt", "chosen_text_list"]], preserve_index=False
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        labels: list[list[int]] = []

        for prompt, answer in zip(examples["prompt"], examples["chosen_text_list"]):
            if isinstance(answer, list):
                answer = answer[0]

            user_text = format_user_prompt(
                tokenizer=tokenizer,
                prompt=prompt,
                enable_thinking=enable_thinking,
            )

            user_ids = tokenizer(
                user_text,
                add_special_tokens=False,
            )["input_ids"]

            answer_ids = tokenizer(
                answer,
                add_special_tokens=False,
            )["input_ids"] + [tokenizer.eos_token_id]

            max_prompt_len = max_length - min(len(answer_ids), 1200)
            if len(user_ids) > max_prompt_len:
                user_ids = user_ids[:max_prompt_len]

            remaining = max_length - len(user_ids)
            if len(answer_ids) > remaining:
                answer_ids = answer_ids[:remaining]

            ids = user_ids + answer_ids
            attn = [1] * len(ids)
            lbl = [-100] * len(user_ids) + answer_ids

            input_ids.append(ids)
            attention_masks.append(attn)
            labels.append(lbl)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
            "labels": labels,
        }

    tokenized_train = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    tokenized_eval = eval_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    def collate_fn(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        batch_input_ids = [torch.tensor(b["input_ids"], dtype=torch.long) for b in batch]
        batch_attention_mask = [
            torch.tensor(b["attention_mask"], dtype=torch.long) for b in batch
        ]
        batch_labels = [torch.tensor(b["labels"], dtype=torch.long) for b in batch]

        padded_input_ids = pad_sequence(
            batch_input_ids,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        )
        padded_attention_mask = pad_sequence(
            batch_attention_mask,
            batch_first=True,
            padding_value=0,
        )
        padded_labels = pad_sequence(
            batch_labels,
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
            "labels": padded_labels,
        }

    train_dataloader = DataLoader(
        tokenized_train,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    eval_dataloader = DataLoader(
        tokenized_eval,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or DEFAULT_TARGET_MODULES,
        bias="none",
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr)
    total_steps = (
        len(train_dataloader) * epochs + gradient_accumulation_steps - 1
    ) // gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            labels = batch["labels"].to(model.device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0 or (step + 1) == len(
                train_dataloader
            ):
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                print(
                    f"Epoch {epoch + 1}/{epochs} | Step {step + 1}/{len(train_dataloader)} | Train Loss: {loss.item() * gradient_accumulation_steps:.4f}"
                )

        avg_train_loss = epoch_loss / max(len(train_dataloader), 1)

        model.eval()
        eval_loss = 0.0
        with torch.no_grad():
            for batch in eval_dataloader:
                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                eval_loss += outputs.loss.item()

        avg_eval_loss = eval_loss / max(len(eval_dataloader), 1)
        print(
            f"=== Epoch {epoch + 1}/{epochs} | Avg Train Loss: {avg_train_loss:.4f} | Avg Eval Loss: {avg_eval_loss:.4f} ==="
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    if zip_archive_name:
        shutil.make_archive(zip_archive_name, "zip", out_path)

    del optimizer, scheduler, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path
