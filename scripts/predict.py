import argparse

from configs.config import MODEL_DIR
from src.inference import VoiceFatiguePredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path", help="Tahmin edilecek ses dosyası")
    parser.add_argument("--model-dir", default=str(MODEL_DIR / "final"))
    args = parser.parse_args()

    predictor = VoiceFatiguePredictor(args.model_dir)
    label, confidence = predictor.predict(args.audio_path)
    print(f"Tahmin: {label}")
    print(f"Güven: %{confidence * 100:.2f}")


if __name__ == "__main__":
    main()
