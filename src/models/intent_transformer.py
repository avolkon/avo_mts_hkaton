"""Fine-tuning distilroberta для intent (опционально, требует GPU/время)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.eval.metrics import macro_f1
from src.utils.seed import set_seed


class IntentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.enc = tokenizer(
            texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def train_transformer(
    train_df: pd.DataFrame,
    model_name: str = "distilroberta-base",
    max_len: int = 128,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 3e-5,
    out_dir: Path | None = None,
) -> tuple[Path, dict]:
    set_seed(42)
    out = Path(out_dir or "artifacts/intent/transformer")
    out.mkdir(parents=True, exist_ok=True)

    labels = sorted(train_df["intent"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    texts = (train_df["context"].fillna("") + " [SEP] " + train_df["text"]).tolist()
    y = [label2id[v] for v in train_df["intent"]]

    tr_texts, va_texts, tr_y, va_y = train_test_split(
        texts, y, test_size=0.15, random_state=42, stratify=y
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = IntentDataset(tr_texts, tr_y, tokenizer, max_len)
    val_ds = IntentDataset(va_texts, va_y, tokenizer, max_len)

    def compute_metrics(eval_pred):
        logits, labels_arr = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"macro_f1": macro_f1(labels_arr, pred)}

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))

    va_pred = trainer.predict(val_ds)
    pred_ids = np.argmax(va_pred.predictions, axis=-1)
    metrics = {
        "val_macro_f1": macro_f1(va_y, pred_ids),
        "label2id": label2id,
        "model_name": model_name,
    }
    with (out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return out / "final", metrics