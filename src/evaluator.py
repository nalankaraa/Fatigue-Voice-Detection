import time
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import Trainer

from configs.config import N_REPEAT
from src.metrics import full_metrics


def evaluate_test_set(
    trainer: Trainer,
    test_processed: list[dict[str, Any]],
) -> tuple[dict, np.ndarray, np.ndarray, float]:
    test_dataset = Dataset.from_list(test_processed)
    output = trainer.predict(test_dataset)

    logits = output.predictions
    labels = output.label_ids
    predictions = np.argmax(logits, axis=-1)
    probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    positive_probabilities = probabilities[:, 1]
    metrics = full_metrics(labels, predictions, positive_probabilities)

    device = next(trainer.model.parameters()).device
    sample = test_processed[0]
    sample_input = {
        "input_values": torch.tensor(sample["input_values"]).unsqueeze(0).to(device),
        "attention_mask": torch.tensor(sample["attention_mask"]).unsqueeze(0).to(device),
    }

    trainer.model.eval()
    with torch.no_grad():
        _ = trainer.model(**sample_input).logits

    start = time.time()
    with torch.no_grad():
        for _ in range(N_REPEAT):
            _ = trainer.model(**sample_input).logits
    inference_time_ms = (time.time() - start) / N_REPEAT * 1000

    return metrics, labels, predictions, inference_time_ms
