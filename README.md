# Voice Fatigue Detection with Wav2Vec2

Wav2Vec2 tabanlı ikili ses yorgunluğu sınıflandırma projesi.

## Veri yapısı

```text
data/raw/
├── fatigue/
└── non_fatigue/
```

## Eğitim

```bash
python -m scripts.train
```

## Tek dosya tahmini

```bash
python -m scripts.predict path/to/audio.wav
```
