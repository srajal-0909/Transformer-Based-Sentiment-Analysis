from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "bert_sentiment"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"

# Default to BERT-Mini (4 layers, 256 hidden) for fast CPU training;
# pass --model-name bert-base-uncased on GPU for full 110M parameter BERT.
DEFAULT_MODEL_NAME = "google/bert_uncased_L-4_H-256_A-4"

ID2LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

SEED = 42
MAX_LENGTH = 96
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
DROPOUT = 0.2

# Default sample caps for CPU training (set None to use full dataset)
DEFAULT_TRAIN_SAMPLES = 6000
DEFAULT_VAL_SAMPLES = 1500
DEFAULT_TEST_SAMPLES = 3000
