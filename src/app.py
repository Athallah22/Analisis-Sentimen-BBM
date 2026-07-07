"""
Dashboard Analisis Sentimen BBM
================================
Jalankan dengan:
    streamlit run src/app.py

Pastikan file-file ini sudah ada (hasil dari `python src/main.py` dan `src/finetune_bert.py`):
    - data/processed/Data_BBM_Labeled_BERT.json
    - models/tfidf_vectorizer.pkl
    - models/model_svm.pkl, ... (model klasik)
    - models/evaluation_results.json
    - models/finetuned-bert-sentiment/ (folder model BERT)
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
import torch
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

# This structure makes the app runnable from root using `streamlit run src/app.py`
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import setup_logging, LABELED_DATA_FILE, MODEL_PATHS, TFIDF_VECTORIZER_PATH, EVALUATION_RESULTS_PATH, ACCURACY_SUMMARY_PATH, TEST_SET_PATH, FINETUNED_BERT_PATH

logger = setup_logging(__name__)

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Dashboard Analisis Sentimen BBM",
    layout="wide"
)

# ============================================================
# LOAD DATA & MODEL (CACHED biar tidak load ulang setiap interaksi)
# ============================================================
@st.cache_data
def load_data():
    if not LABELED_DATA_FILE.exists():
        st.error(f"File data tidak ditemukan di {LABELED_DATA_FILE}. Jalankan `python src/main.py` terlebih dahulu.")
        return None, None
    df = pd.read_json(LABELED_DATA_FILE, encoding='utf-8')
    
    if not TEST_SET_PATH.exists():
        st.error(f"File test set tidak ditemukan di {TEST_SET_PATH}. Jalankan `python src/main.py` terlebih dahulu.")
        return df, None
    test_df = pd.read_json(TEST_SET_PATH, encoding='utf-8')
    return df, test_df

@st.cache_resource
def load_classical_models():
    models = {}
    try:
        with open(TFIDF_VECTORIZER_PATH, 'rb') as f:
            tfidf = pickle.load(f)

        for name, path in MODEL_PATHS.items():
            with open(path, 'rb') as f:
                models[name] = pickle.load(f)
    except FileNotFoundError as e:
        st.error(f"File model klasik tidak ditemukan: {e}. Jalankan `python src/main.py` terlebih dahulu.")
        return None, None
    return tfidf, models

@st.cache_resource
def load_bert_model():
    """Memuat model dan tokenizer fine-tuned BERT."""
    if not FINETUNED_BERT_PATH.exists() or not (FINETUNED_BERT_PATH / "config.json").exists():
        st.error(f"Folder model fine-tuned BERT tidak ditemukan di {FINETUNED_BERT_PATH}. Jalankan `src/finetune_bert.py`.")
        return None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(FINETUNED_BERT_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(FINETUNED_BERT_PATH)
        return tokenizer, model
    except Exception as e:
        st.error(f"Gagal memuat model BERT: {e}")
        return None, None

@st.cache_data
def load_evaluation():
    try:
        with open(EVALUATION_RESULTS_PATH, 'r', encoding='utf-8') as f:
            results = json.load(f)
        summary = pd.read_json(ACCURACY_SUMMARY_PATH)
    except FileNotFoundError as e:
        st.error(f"File evaluasi tidak ditemukan: {e}. Jalankan `python src/main.py` terlebih dahulu.")
        return None, None
    return results, summary

@st.cache_data
def calculate_bert_metrics(test_df, _tokenizer, _model):
    """Menghitung metrik evaluasi untuk model BERT pada test set."""
    if test_df is None or _tokenizer is None or _model is None:
        return None

    st.info("Mengevaluasi model Fine-tuned BERT pada test set. Ini mungkin memakan waktu...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model.to(device)
    
    y_true = test_df['label'].tolist()
    texts = test_df['text'].tolist()
    y_pred = []
    
    batch_size = 32
    for i in tqdm(range(0, len(texts), batch_size), desc="Prediksi BERT"):
        batch_texts = texts[i:i+batch_size]
        inputs = _tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            logits = _model(**inputs).logits
        predictions = torch.argmax(logits, dim=-1)
        y_pred.extend([_model.config.id2label[p.item()] for p in predictions])

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()
    labels = sorted(list(set(y_true)))

    bert_results = {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'labels': labels,
    }
    return bert_results

# --- EKSEKUSI PEMUATAN DATA ---
df, test_df = load_data()
tfidf, classical_models = load_classical_models()
eval_results, summary_df = load_evaluation()
bert_tokenizer, bert_model = load_bert_model()

# Gabungkan hasil evaluasi BERT jika ada
if bert_tokenizer and bert_model and test_df is not None:
    # Cek apakah hasil evaluasi BERT sudah ada
    if 'Fine-tuned BERT' not in eval_results:
        st.warning("Menghitung ulang metrik untuk Fine-tuned BERT. Proses ini hanya berjalan sekali jika hasilnya sudah tersimpan.")
        bert_eval = calculate_bert_metrics(test_df, bert_tokenizer, bert_model)
        if bert_eval:
            eval_results['Fine-tuned BERT'] = bert_eval
            # Simpan kembali hasil evaluasi ke file agar tidak dihitung ulang
            with open(EVALUATION_RESULTS_PATH, 'w', encoding='utf-8') as f:
                json.dump(eval_results, f, ensure_ascii=False, indent=4)
            
            # Perbarui summary_df dan simpan juga
            new_row = pd.DataFrame([{'Model': 'Fine-tuned BERT', 'Akurasi': bert_eval['accuracy']}])
            summary_df = pd.concat([summary_df, new_row], ignore_index=True).sort_values('Akurasi', ascending=False)
            summary_df.to_json(ACCURACY_SUMMARY_PATH, orient='records', indent=4, force_ascii=False)
    # Jika sudah ada, pastikan summary_df juga punya data BERT
    elif 'Fine-tuned BERT' not in summary_df['Model'].values and 'Fine-tuned BERT' in eval_results:
        bert_eval_from_file = eval_results['Fine-tuned BERT']
        new_row = pd.DataFrame([{'Model': 'Fine-tuned BERT', 'Akurasi': bert_eval_from_file['accuracy']}])
        summary_df = pd.concat([summary_df, new_row], ignore_index=True).sort_values('Akurasi', ascending=False)

# ============================================================
# SIDEBAR NAVIGASI
# ============================================================
st.sidebar.title("Analisis Sentimen BBM")

if df is None or classical_models is None or eval_results is None:
    st.warning("Beberapa komponen gagal dimuat. Pastikan pipeline training telah dijalankan.")
    st.stop()

page = st.sidebar.radio(
    "Pilih Halaman",
    ["Overview", "Eksplorasi Data", "Perbandingan Model"],
)

# ============================================================
# HALAMAN 1: OVERVIEW
# ============================================================
if page == "Overview":
    st.title("Dashboard Analisis Sentimen Kebijakan BBM")
    st.markdown("Ringkasan hasil analisis sentimen publik terhadap isu BBM dari data media sosial.")

    col1, col2, col3, col4 = st.columns(4)
    total_data = len(df)
    total_positif = (df['sentiment_bert'] == 'positif').sum()
    total_negatif = (df['sentiment_bert'] == 'negatif').sum()
    total_netral = (df['sentiment_bert'] == 'netral').sum()

    col1.metric("Total Data", f"{total_data:,}")
    col2.metric("Positif", f"{total_positif:,}", f"{total_positif/total_data*100:.1f}%")
    col3.metric("Negatif", f"{total_negatif:,}", f"{total_negatif/total_data*100:.1f}%")
    col4.metric("Netral", f"{total_netral:,}", f"{total_netral/total_data*100:.1f}%")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Distribusi Sentimen")
        sentiment_counts = df['sentiment_bert'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentimen', 'Jumlah']
        color_map = {'positif': '#2ecc71', 'negatif': '#e74c3c', 'netral': '#95a5a6'}
        fig_pie = px.pie(
            sentiment_counts, names='Sentimen', values='Jumlah',
            color='Sentimen', color_discrete_map=color_map, hole=0.4,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Model Terbaik")
        best_model_data = summary_df.iloc[0]
        st.success(f"**{best_model_data['Model']}** — Akurasi: **{best_model_data['Akurasi']*100:.2f}%**")

        fig_bar = px.bar(
            summary_df, x='Model', y='Akurasi', text_auto='.2%',
            color='Model', title="Perbandingan Akurasi Model",
        )
        fig_bar.update_layout(yaxis_tickformat='.0%')
        st.plotly_chart(fig_bar, use_container_width=True)

# ============================================================
# HALAMAN 2: EKSPLORASI DATA
# ============================================================
elif page == "Eksplorasi Data":
    st.title("Eksplorasi Data")

    sentiment_filter = st.multiselect(
        "Filter berdasarkan sentimen",
        options=df['sentiment_bert'].unique().tolist(),
        default=df['sentiment_bert'].unique().tolist(),
    )
    filtered_df = df[df['sentiment_bert'].isin(sentiment_filter)]

    st.subheader(f"Data Komentar ({len(filtered_df)} baris)")
    display_cols = [c for c in ['text', 'final_text_bert', 'sentiment_bert'] if c in filtered_df.columns]
    st.dataframe(filtered_df[display_cols], use_container_width=True, height=350)

    st.markdown("---")
    st.subheader("Word Cloud per Sentimen")

    wc_col1, wc_col2 = st.columns(2)

    def generate_wordcloud(text_series, title, colormap):
        text = ' '.join(text_series.astype(str))
        if not text.strip():
            st.info(f"Tidak ada data untuk {title}")
            return
        wc = WordCloud(
            width=600, height=400, background_color='white', colormap=colormap
        ).generate(text)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title)
        st.pyplot(fig)

    with wc_col1:
        pos_text = df[df['sentiment_bert'] == 'positif']['final_text_bert']
        generate_wordcloud(pos_text, "Kata Dominan - Sentimen Positif", 'Greens')

    with wc_col2:
        neg_text = df[df['sentiment_bert'] == 'negatif']['final_text_bert']
        generate_wordcloud(neg_text, "Kata Dominan - Sentimen Negatif", 'Reds')

# ============================================================
# HALAMAN 3: PERBANDINGAN MODEL
# ============================================================
elif page == "Perbandingan Model":
    st.title("Perbandingan Performa Model")

    st.subheader("Tabel Ringkasan Akurasi")
    st.dataframe(
        summary_df.style.format({'Akurasi': '{:.2%}'}),
        use_container_width=True,
    )

    st.markdown("---")
    selected_model = st.selectbox("Pilih model untuk detail evaluasi", list(eval_results.keys()))

    detail = eval_results[selected_model]
    st.metric("Akurasi", f"{detail['accuracy']*100:.2f}%")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Classification Report")
        report_df = pd.DataFrame(detail['classification_report']).transpose()
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

    with col2:
        st.subheader("Confusion Matrix")
        labels = detail['labels']
        cm = np.array(detail['confusion_matrix'])
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=labels, y=labels,
            text=cm, texttemplate="%{text}",
            colorscale='Blues',
        ))
        fig_cm.update_layout(
            xaxis_title="Prediksi", yaxis_title="Aktual",
            height=400,
        )
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)
