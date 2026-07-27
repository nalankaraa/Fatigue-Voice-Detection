from pathlib import Path

import librosa
import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor

from configs.config import ID2LABEL, MAX_SAMPLES, SAMPLE_RATE


class VoiceFatiguePredictor:
    def __init__(self, model_dir: str | Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, audio_path: str | Path) -> tuple[str, float]:
        audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE)
        if len(audio) > MAX_SAMPLES:
            audio = audio[:MAX_SAMPLES]

        inputs = self.processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=MAX_SAMPLES,
            return_attention_mask=True,
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        prediction_id = int(torch.argmax(logits, dim=-1).item())
        confidence = float(torch.softmax(logits, dim=-1)[0, prediction_id].item())
        return ID2LABEL[prediction_id], confidence
