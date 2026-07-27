from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
METRICS_DIR = OUTPUT_DIR / "metrics"
LOGS_DIR = OUTPUT_DIR / "logs"

MODEL_NAME = "facebook/wav2vec2-base"
SAMPLE_RATE = 16_000
MAX_DURATION = 5
MAX_SAMPLES = SAMPLE_RATE * MAX_DURATION
N_REPEAT = 50

BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
SEED = 42
N_FOLDS = 5
TEST_RATIO = 0.20
FINAL_VALIDATION_RATIO = 0.12
DATALOADER_NUM_WORKERS = 2
LOGGING_STEPS = 10

LABEL2ID = {"non_fatigue": 0, "fatigue": 1}
ID2LABEL = {0: "non_fatigue", 1: "fatigue"}
METRIC_KEYS = [
    "Accuracy",
    "Precision",
    "Recall",
    "Sensitivity",
    "Specificity",
    "F1-Score",
    "AUC",
]
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3")
