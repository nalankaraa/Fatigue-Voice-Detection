import random
from pathlib import Path
from typing import TypedDict

import librosa
from sklearn.model_selection import train_test_split

from configs.config import LABEL2ID, SEED, SUPPORTED_EXTENSIONS, TEST_RATIO


class AudioItem(TypedDict):
    path: str
    label: int


def load_audio_paths(data_dir: Path) -> list[AudioItem]:
    items: list[AudioItem] = []

    for label_name, label_id in LABEL2ID.items():
        folder = data_dir / label_name
        if not folder.exists():
            print(f"Klasör bulunamadı: {folder}")
            continue

        files = [
            file
            for file in folder.rglob("*")
            if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        print(f"{label_name}: {len(files)} dosya")

        for file in files:
            items.append({"path": str(file), "label": label_id})

    random.Random(SEED).shuffle(items)
    print(f"Toplam: {len(items)} dosya")
    return items


def split_dataset(
    items: list[AudioItem], test_ratio: float = TEST_RATIO
) -> tuple[list[AudioItem], list[AudioItem]]:
    labels = [item["label"] for item in items]
    trainval_items, test_items = train_test_split(
        items,
        test_size=test_ratio,
        random_state=SEED,
        stratify=labels,
    )
    return trainval_items, test_items


def get_duration_safe(path: str) -> float | None:
    try:
        return float(librosa.get_duration(path=path))
    except TypeError:
        try:
            return float(librosa.get_duration(filename=path))
        except Exception:
            return None
    except Exception:
        return None
