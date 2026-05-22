from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
METRICS_FILE = BASE_DIR / "notebooks" / "model_performance_cpu.csv"
TRAINING_DIR = BASE_DIR / "data" / "training"
TRAIN_CSV = TRAINING_DIR / "Training.csv"
TEST_CSV = TRAINING_DIR / "test.csv"
