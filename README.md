# 🎙️ Voice Fatigue Detection using Wav2Vec2

A deep learning project for automatic **voice fatigue classification** using Facebook's **Wav2Vec2** model. This project investigates whether a speaker's voice indicates signs of vocal fatigue by fine-tuning a pretrained speech representation model.

---

## 📌 Overview

Voice fatigue is an important indicator in fields such as healthcare, telemedicine, call centers, education, and human-computer interaction. Prolonged voice usage may lead to vocal strain, affecting communication quality and vocal health.

This project aims to automatically classify speech recordings into two categories:

- **Fatigue**
- **Non-Fatigue**

using a transformer-based speech model trained on raw audio signals.

---

## ✨ Features

- Fine-tuning **Facebook Wav2Vec2 Base**
- Automatic audio preprocessing
- 5-Fold Cross Validation
- Final model training
- Performance evaluation
- Confusion Matrix
- ROC Curve
- Precision / Recall / F1 Score
- Accuracy & AUC calculation
- Single audio inference
- Modular project structure
- Google Colab compatible

---

# 🏗️ Project Structure

```text
voice-fatigue-detection/
│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   ├── logs/
│   └── metrics/
│
├── scripts/
│
├── src/
│
├── tests/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# 🧠 Model

The project uses

> **facebook/wav2vec2-base**

from Hugging Face Transformers.

Unlike traditional handcrafted acoustic features (MFCC, Chroma, etc.), Wav2Vec2 learns speech representations directly from raw waveform signals.

---

# 📂 Dataset

Unlike many voice classification projects, this work **does not rely on a publicly available dataset**.

The dataset was **collected and constructed manually** by gathering publicly available speech recordings from online platforms such as YouTube. Each recording was carefully processed through a custom data preparation pipeline, including:

- Audio extraction from source videos
- Segmentation into speech samples
- Quality filtering
- Resampling to **16 kHz**
- Label assignment (**fatigue** / **non-fatigue**)
- Dataset organization for model training

The final dataset is organized as follows:

```text
data/raw/

├── fatigue/
│      audio1.wav
│      audio2.wav
│      ...
│
└── non_fatigue/
       audio1.wav
       audio2.wav
       ...
```

> **Note:** The dataset is not included in this repository due to copyright and distribution restrictions.

# ⚙️ Training Pipeline

```
Audio Files
      │
      ▼
Load Dataset
      │
      ▼
Preprocessing
      │
      ▼
Tokenization
      │
      ▼
5-Fold Cross Validation
      │
      ▼
Final Training
      │
      ▼
Evaluation
      │
      ▼
Inference
```

---

# 📊 Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- Specificity
- Sensitivity
- F1 Score
- ROC-AUC
- Confusion Matrix

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/nalankaraa/Fatigue-Voice-Detection.git
```

Move into the project

```bash
cd Fatigue-Voice-Detection
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Training

```bash
python scripts/train.py
```

---

# 📈 Evaluation

```bash
python scripts/evaluate.py
```

---

# 🎤 Inference

Predict a single audio file

```bash
python scripts/predict.py path/to/audio.wav
```

---

# 🛠️ Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Wav2Vec2
- Scikit-Learn
- NumPy
- Librosa
- Matplotlib
- Pandas

---

# 📊 Results

Example metrics obtained after training:

| Metric | Score |
|---------|-------|
| Accuracy | 89.46% |
| Precision | — |
| Recall | — |
| F1 Score | — |
| ROC-AUC | — |

*(The table can be updated with the final experimental results.)*

---

# 🔬 Future Improvements

- HuBERT comparison
- Whisper Encoder comparison
- Data augmentation
- Multi-class fatigue classification
- Real-time microphone inference
- Streamlit web interface
- ONNX deployment
- TensorRT optimization

