# config.py

import logging
from pathlib import Path

# Definisikan base path dari proyek
BASE_DIR = Path(__file__).resolve().parent.parent

# Path untuk log
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Setup Logging Standar Industri
def setup_logging(name: str = __name__, level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging standar industri dengan format konsisten.
    
    Args:
        name: Nama logger (biasanya __name__ atau nama modul)
        level: Level logging (default: INFO)
    
    Returns:
        Logger instance yang sudah dikonfigurasi
    """
    logger = logging.getLogger(name)
    
    # Hindari duplicate handler
    if logger.handlers:
        return logger
    
    logger.setLevel(level)
    
    # Format standar: timestamp - level - module - message
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (opsional, untuk produksi)
    log_file = LOGS_DIR / f"{name.replace('.', '_')}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

# Path untuk data
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Path untuk output model
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Path file spesifik
RAW_DATA_FILE = RAW_DATA_DIR / "Dataset_BBM.json"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "Data_BBM_Cleaned_BERT.json"
LABELED_DATA_FILE = PROCESSED_DATA_DIR / "Data_BBM_Labeled_BERT.json"

# Path model dan vectorizer
TFIDF_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
EVALUATION_RESULTS_PATH = MODEL_DIR / "evaluation_results.json"
ACCURACY_SUMMARY_PATH = MODEL_DIR / "accuracy_summary.json"
TEST_SET_PATH = MODEL_DIR / "test_set.json"
TRAIN_SET_PATH = MODEL_DIR / "train_set.json"
FINETUNED_BERT_PATH = MODEL_DIR / "finetuned-bert-sentiment"

# Model-model klasik
MODEL_PATHS = {
    "SVM": MODEL_DIR / "model_svm.pkl",
    "Naive Bayes": MODEL_DIR / "model_naive_bayes.pkl",
    "Logistic Regression": MODEL_DIR / "model_logistic_regression.pkl",
}

# Path untuk log
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# Konfigurasi untuk Model Training
TRAINING_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "smote_random_state": 42,
    "tfidf_max_features": 10000,
    "tfidf_ngram_range": (1, 3),
}

# Konfigurasi untuk Pelabelan Data
LABELING_CONFIG = {
    "indobert_model_name": "w11wo/indonesian-roberta-base-sentiment-classifier",
    "batch_size": 128,
    "max_length": 512,
}
