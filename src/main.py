# main.py

import pandas as pd
import argparse
from config import setup_logging, RAW_DATA_FILE, LABELED_DATA_FILE
from data_processing import run_cleaning, run_labeling
from model_training import train_and_evaluate_models

logger = setup_logging(__name__)

def main(skip_labeling: bool = False):
    """
    Menjalankan pipeline analisis sentimen secara lengkap.

    Args:
        skip_labeling (bool): Jika True, lewati langkah pembersihan dan pelabelan,
                              langsung ke training model menggunakan data yang sudah ada.
    """
    if not skip_labeling:
        logger.info("--- Memulai Langkah 1: Pembersihan dan Pelabelan Data ---")
        if not RAW_DATA_FILE.exists():
            logger.error(f"File data mentah tidak ditemukan di {RAW_DATA_FILE}. Hentikan proses.")
            return

        df_raw = pd.read_json(RAW_DATA_FILE, encoding='utf-8')
        logger.info(f"Berhasil memuat {len(df_raw)} data mentah.")
        
        df_cleaned = run_cleaning(df_raw)
        labeled_df = run_labeling(df_cleaned)
        
        logger.info("--- Langkah 1 Selesai ---")
    else:
        logger.info("--- Melewati Langkah 1 (Pembersihan dan Pelabelan) ---")
        if not LABELED_DATA_FILE.exists():
            logger.error(f"File data berlabel tidak ditemukan di {LABELED_DATA_FILE}. "
                          "Jalankan pipeline tanpa '--skip-labeling' terlebih dahulu.")
            return
        labeled_df = pd.read_json(LABELED_DATA_FILE, encoding='utf-8')
        logger.info(f"Berhasil memuat {len(labeled_df)} data yang sudah dilabeli.")

    logger.info("\n--- Memulai Langkah 2: Training Model Klasik ---")
    train_and_evaluate_models(labeled_df)
    logger.info("--- Langkah 2 Selesai ---")
    logger.info("\n>>> Pipeline Selesai <<<")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Analisis Sentimen BBM.")
    parser.add_argument(
        "--skip-labeling",
        action="store_true",
        help="Lewati langkah pembersihan dan pelabelan, langsung ke training model."
    )
    args = parser.parse_args()
    
    main(skip_labeling=args.skip_labeling)
