from collections.abc import Iterable

import librosa
import numpy as np
from transformers import Wav2Vec2Processor

from configs.config import MAX_SAMPLES, MODEL_NAME, SAMPLE_RATE
from src.data_loader import AudioItem


def load_processor(model_name: str = MODEL_NAME) -> Wav2Vec2Processor:
    return Wav2Vec2Processor.from_pretrained(model_name)


def preprocess_item(
    item: AudioItem,
    processor: Wav2Vec2Processor,
) -> dict[str, np.ndarray | int]:
    audio, _ = librosa.load(item["path"], sr=SAMPLE_RATE)

    if len(audio) > MAX_SAMPLES:
        audio = audio[:MAX_SAMPLES]

    inputs = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding="max_length",
        max_length=MAX_SAMPLES,
        return_attention_mask=True,
        truncation=True,
    )

    return {
        "input_values": inputs.input_values.squeeze(0).numpy(),
        "attention_mask": inputs.attention_mask.squeeze(0).numpy(),
        "label": item["label"],
    }


def preprocess_dataset(
    items: Iterable[AudioItem],
    processor: Wav2Vec2Processor,
) -> list[dict[str, np.ndarray | int]]:
    return [preprocess_item(item, processor) for item in items]
