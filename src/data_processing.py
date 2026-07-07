# data_processing.py

import pandas as pd
import re
import emoji
import torch
from transformers import pipeline
from tqdm.auto import tqdm

from config import setup_logging, LABELING_CONFIG, CLEANED_DATA_FILE, LABELED_DATA_FILE

logger = setup_logging(__name__)

# Kamus normalisasi dipindahkan ke sini agar terpusat
NORMALISASI_KATA = {
    # ... (kamus lengkap seperti di notebook)
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "ngga": "tidak", "nggak": "tidak", "kaga": "tidak", 
    "tdk": "tidak", "blm": "belum", "udh": "sudah", "udah": "sudah", "dah": "sudah", "sdh": "sudah",
    "bgt": "banget", "bgttt": "banget", "bgd": "banget", "bingit": "banget",
    "jg": "juga", "trs": "terus", "trus": "terus", "hrs": "harus", "pgn": "ingin", "pengen": "ingin",
    "dr": "dari", "sm": "sama", "dg": "dengan", "dgn": "dengan", "kl": "kalau", "klo": "kalau", "kalo": "kalau",
    "kyk": "seperti", "kek": "seperti", "kayak": "seperti", "gmn": "bagaimana", "gimana": "bagaimana",
    "dtg": "datang", "skrg": "sekarang", "tuh": "itu", "nih": "ini", "ni": "ini", "tu": "itu",
    "gue": "saya", "gw": "saya", "aku": "saya", "lu": "kamu", "elo": "kamu", "lo": "kamu", "kelen": "kalian",
    "engga": "tidak", "iye": "iya", "y": "iya", "g": "tidak", "krn": "karena", "karna": "karena", "pdhl": "padahal", 
    "emg": "memang", "emang": "memang", "gtu": "begitu", "gitu": "begitu", "jd": "jadi", "jdi": "jadi",
    "sampe": "sampai", "smp": "sampai", "cmn": "hanya", "cuma": "hanya",
    "gapapa": "tidak apa", "gpp": "tidak apa", "mah": "", "teh": "",
    "cape": "capek", "mager": "malas gerak", "gabut": "tidak sibuk", "jgn": "jangan", 
    "kasih": "beri", "bikin": "buat", "pake": "pakai", "dpt": "dapat", "dapet": "dapat",
    "bbm": "bahan bakar minyak", "solar": "bahan bakar solar", "bnsin": "bensin",
    "pertamax": "pertamax", "pertalite": "pertalite", "premium": "premium",
    "spbu": "stasiun pengisian bahan bakar", "pom": "pompa",
    "demo": "demonstrasi", "didemo": "didemonstrasi", "protes": "protes",
    "pmrnth": "pemerintah", "jokowi": "presiden", "prabowo": "presiden", "mentri": "menteri",
    "ngantri": "antri", "ngantre": "antri", "antre": "antri", "ngecor": "timbun", "nimbun": "timbun",
    "bagus": "bagus", "bgs": "bagus", "jelek": "jelek", "buruk": "buruk", "parah": "buruk", "ancur": "buruk", 
    "mantap": "mantap", "ok": "baik", "oke": "baik",
    "nangis": "menangis", "mewek": "menangis", "ngakak": "tertawa", "wkwk": "", "wkwkwk": "", "njir": "", "anjay": "",
    "anjing": "kasar", "ajg": "kasar", "asu": "kasar", "babi": "kasar", "bangsat": "kasar", 
    "kontol": "kasar", "memek": "kasar", "tai": "kasar", "taik": "kasar", "sialan": "kasar",
    "bodoh": "bodoh", "idiot": "bodoh", "tolol": "bodoh", "goblok": "bodoh", "bego": "bodoh", "dongo": "bodoh",
    "ngapusi": "bohong", "bohong": "bohong", "tipu": "tipu", "omdo": "bohong"
}

def clean_text_for_bert(text: str) -> str:
    """Membersihkan teks untuk input model IndoBERT."""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = emoji.demojize(text, language='id').replace(':', ' ').replace('_', ' ')
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = text.split()
    normalized_tokens = [NORMALISASI_KATA.get(word, word) for word in tokens]
    
    return ' '.join(normalized_tokens)

def run_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan proses pembersihan pada DataFrame."""
    logger.info("Memulai proses pembersihan teks...")
    df['final_text_bert'] = df['text'].apply(clean_text_for_bert)
    df[['id', 'text', 'final_text_bert']].to_json(
        CLEANED_DATA_FILE, orient='records', force_ascii=False, indent=2
    )
    logger.info(f"Data bersih disimpan di: {CLEANED_DATA_FILE}")
    return df

def _batch_labeling(texts: pd.Series, sentiment_analyzer) -> list:
    """Memberi label pada serangkaian teks dalam batch."""
    results = []
    text_list = texts.astype(str).tolist()
    
    for i in tqdm(range(0, len(text_list), LABELING_CONFIG['batch_size']), desc="Menganalisis Sentimen"):
        batch = text_list[i:i + LABELING_CONFIG['batch_size']]
        try:
            predictions = sentiment_analyzer(
                batch, truncation=True, max_length=LABELING_CONFIG['max_length']
            )
            results.extend([pred['label'] for pred in predictions])
        except Exception as e:
            logger.error(f"Error pada batch {i}: {e}")
            # Tambahkan placeholder jika terjadi error
            results.extend(['error'] * len(batch))
            
    return results

def run_labeling(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan proses pelabelan sentimen otomatis dengan IndoBERT."""
    logger.info("Menyiapkan model IndoBERT untuk pelabelan sentimen...")
    device = 0 if torch.cuda.is_available() else -1
    model_name = LABELING_CONFIG['indobert_model_name']
    
    sentiment_analyzer = pipeline(
        "sentiment-analysis", model=model_name, tokenizer=model_name, device=device
    )
    
    logger.info("Memulai pelabelan sentimen dengan AI...")
    df['indobert_label'] = _batch_labeling(df['final_text_bert'], sentiment_analyzer)
    
    label_mapping = {'positive': 'positif', 'negative': 'negatif', 'neutral': 'netral'}
    df['sentiment_bert'] = df['indobert_label'].map(label_mapping)
    
    # Simpan hasil akhir
    kolom_simpan = ['id', 'text', 'final_text_bert', 'sentiment_bert']
    df[kolom_simpan].to_json(LABELED_DATA_FILE, orient='records', force_ascii=False, indent=2)
    logger.info(f"Data berlabel disimpan di: {LABELED_DATA_FILE}")
    logger.info("Distribusi Sentimen Hasil Pelabelan:")
    logger.info(f"\n{df['sentiment_bert'].value_counts()}")
    
    return df
