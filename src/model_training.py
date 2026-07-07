# model_training.py

import pandas as pd
import pickle
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import (
    setup_logging,
    TRAINING_CONFIG, 
    TFIDF_VECTORIZER_PATH, 
    MODEL_PATHS,
    EVALUATION_RESULTS_PATH,
    ACCURACY_SUMMARY_PATH,
    TEST_SET_PATH,
    TRAIN_SET_PATH # Tambahkan TRAIN_SET_PATH
)

logger = setup_logging(__name__)

def train_and_evaluate_models(df: pd.DataFrame):
    """
    Menjalankan pipeline lengkap untuk training model klasik:
    1. Membagi data (Train/Test)
    2. Vektorisasi TF-IDF
    3. Resampling dengan SMOTE pada data training
    4. Melatih dan mengevaluasi 3 model
    5. Menyimpan model, vectorizer, dan hasil evaluasi
    """
    logger.info("Memulai pipeline training model...")

    # 1. Pra-pemrosesan dan Pembagian Data
    df['final_text_bert'] = df['final_text_bert'].fillna('').astype(str)
    df = df[df['final_text_bert'].str.strip() != ''].reset_index(drop=True)
    
    X_text = df['final_text_bert']
    y = df['sentiment_bert']

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, 
        test_size=TRAINING_CONFIG['test_size'], 
        random_state=TRAINING_CONFIG['random_state'], 
        stratify=y
    )
    logger.info(f"Data dibagi: {len(X_train_text)} train, {len(X_test_text)} test.")

    # Simpan train set
    train_set_df = pd.DataFrame({
        'final_text_bert': X_train_text,
        'sentiment_bert': y_train
    })
    train_set_df.to_json(TRAIN_SET_PATH, orient='records', force_ascii=False, indent=2)
    logger.info(f"Train set disimpan di {TRAIN_SET_PATH}")


    # 2. Vektorisasi TF-IDF
    vectorizer = TfidfVectorizer(
        ngram_range=TRAINING_CONFIG['tfidf_ngram_range'], 
        max_features=TRAINING_CONFIG['tfidf_max_features']
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)
    logger.info(f"Vektorisasi TF-IDF selesai. Shape data training: {X_train_tfidf.shape}")

    # Simpan vectorizer
    with open(TFIDF_VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    logger.info(f"Vectorizer disimpan di {TFIDF_VECTORIZER_PATH}")

    # 3. Resampling dengan SMOTE (Dinonaktifkan untuk menggunakan class_weight)
    # smote = SMOTE(random_state=TRAINING_CONFIG['smote_random_state'])
    # X_train_resampled, y_train_resampled = smote.fit_resample(X_train_tfidf, y_train)
    # logging.info("Resampling SMOTE pada data training selesai.")
    # logging.info(f"Distribusi label setelah SMOTE:\n{pd.Series(y_train_resampled).value_counts()}")

    # Langsung menggunakan data TF-IDF tanpa resampling
    X_train_resampled, y_train_resampled = X_train_tfidf, y_train

    # 4. Training dan Evaluasi Model dengan Penyeimbangan Kelas
    models = {
        'SVM': LinearSVC(
            random_state=TRAINING_CONFIG['random_state'], 
            max_iter=10000, 
            class_weight='balanced'  # Menambahkan bobot kelas
        ),
        'Naive Bayes': MultinomialNB(), # Naive Bayes tidak mendukung class_weight, biarkan apa adanya
        'Logistic Regression': LogisticRegression(
            random_state=TRAINING_CONFIG['random_state'], 
            max_iter=1000, 
            class_weight='balanced'  # Menambahkan bobot kelas
        ),
    }

    results = {}
    summary_data = []

    for name, model in models.items():
        logger.info(f"--- Melatih model: {name} ---")
        model.fit(X_train_resampled, y_train_resampled)
        y_pred = model.predict(X_test_tfidf)
        # Ambil probabilitas (hanya untuk model yang mendukung)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test_tfidf)
            y_conf = np.max(probs, axis=1)
        else:
            y_conf = [1.0] * len(y_pred) # Placeholder untuk model tanpa predict_proba

        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred).tolist()

        logger.info(f"Akurasi {name}: {acc:.4f}")
        
        results[name] = {
            'accuracy': acc,
            'classification_report': report,
            'confusion_matrix': cm,
            'labels': sorted(y.unique().tolist()),
        }
        summary_data.append({'Model': name, 'Akurasi': acc})

        # Simpan model yang sudah dilatih
        with open(MODEL_PATHS[name], 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model {name} disimpan di {MODEL_PATHS[name]}")

    # 5. Simpan Hasil Evaluasi
    with open(EVALUATION_RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Hasil evaluasi disimpan di {EVALUATION_RESULTS_PATH}")
    
    summary_df = pd.DataFrame(summary_data).sort_values('Akurasi', ascending=False).reset_index(drop=True)
    summary_df.to_json(ACCURACY_SUMMARY_PATH, orient='records', indent=2)
    logger.info(f"Ringkasan akurasi disimpan di {ACCURACY_SUMMARY_PATH}")

    # Simpan test set dengan confidence scores
    test_set_df = y_test.to_frame().join(X_test_text)
    # y_conf dihitung di dalam loop, jadi kita tambahkan setelahnya
    
    # Ambil y_conf dari model terakhir (atau model yg dipilih)
    # Untuk konsistensi, kita akan simpan test set tanpa confidence dulu
    # lalu kita bisa tambahkan di app.py jika perlu
    test_set_df.to_json(TEST_SET_PATH, orient='records', force_ascii=False, indent=2)
    logger.info(f"Test set disimpan di {TEST_SET_PATH}")

    
    logger.info("Pipeline training model selesai.")
    logger.info(f"Model terbaik:\n{summary_df.iloc[0]}")

    return summary_df
