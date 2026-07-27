from pathlib import Path

import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments

from configs.config import (
    BATCH_SIZE,
    DATALOADER_NUM_WORKERS,
    EPOCHS,
    LEARNING_RATE,
    LOGGING_STEPS,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from src.callbacks import LossHistoryCallback
from src.metrics import compute_metrics
from src.model import create_model


def build_trainer(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    output_dir: Path,
) -> tuple[Trainer, LossHistoryCallback]:
    output_dir.mkdir(parents=True, exist_ok=True)
    callback = LossHistoryCallback()

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=str(output_dir / "logs"),
        logging_steps=LOGGING_STEPS,
        fp16=torch.cuda.is_available(),
        save_safetensors=False,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=create_model(),
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[callback],
    )
    return trainer, callback
