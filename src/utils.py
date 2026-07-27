import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from configs.config import FIGURES_DIR, LOGS_DIR, METRICS_DIR, MODEL_DIR, SEED


def create_output_directories() -> None:
    for directory in (MODEL_DIR, FIGURES_DIR, METRICS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
