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
    - models/test_set.json
    - models/finetuned-bert-sentiment/ (folder model BERT)
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import pickle
import re
import torch
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

# This structure makes the app runnable from root using `streamlit run src/app.py`
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    setup_logging,
    LABELED_DATA_FILE,
    MODEL_PATHS,
    TFIDF_VECTORIZER_PATH,
    EVALUATION_RESULTS_PATH,
    ACCURACY_SUMMARY_PATH,
    TEST_SET_PATH,
    FINETUNED_BERT_PATH,
)

logger = setup_logging(__name__)

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Dashboard Analisis Sentimen BBM",
    layout="wide",
)

SENTIMENT_COLORS = {"positif": "#2ecc71", "negatif": "#e74c3c", "netral": "#95a5a6"}

# ============================================================
# LOAD DATA & MODEL (CACHED biar tidak load ulang setiap interaksi)
# ============================================================
@st.cache_data
def load_data():
    if not LABELED_DATA_FILE.exists():
        st.error(f"File data tidak ditemukan di {LABELED_DATA_FILE}. Jalankan `python src/main.py` terlebih dahulu.")
        return None, None
    df = pd.read_json(LABELED_DATA_FILE, encoding="utf-8")

    if not TEST_SET_PATH.exists():
        st.error(f"File test set tidak ditemukan di {TEST_SET_PATH}. Jalankan `python src/main.py` terlebih dahulu.")
        return df, None
    test_df = pd.read_json(TEST_SET_PATH, encoding="utf-8")
    return df, test_df


@st.cache_resource
def load_classical_models():
    models = {}
    try:
        with open(TFIDF_VECTORIZER_PATH, "rb") as f:
            tfidf = pickle.load(f)

        for name, path in MODEL_PATHS.items():
            with open(path, "rb") as f:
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
        model.eval()
        return tokenizer, model
    except Exception as e:
        st.error(f"Gagal memuat model BERT: {e}")
        return None, None


@st.cache_data
def load_evaluation():
    try:
        with open(EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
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

    y_true = test_df["label"].tolist()
    texts = test_df["text"].tolist()
    y_pred = []

    batch_size = 32
    for i in tqdm(range(0, len(texts), batch_size), desc="Prediksi BERT"):
        batch_texts = texts[i : i + batch_size]
        inputs = _tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            logits = _model(**inputs).logits
        predictions = torch.argmax(logits, dim=-1)
        y_pred.extend([_model.config.id2label[p.item()] for p in predictions])

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()
    labels = sorted(list(set(y_true)))

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": labels,
    }


def predict_bert_single(text, tokenizer, model):
    """Prediksi sentimen untuk satu teks menggunakan model BERT, kembalikan label + skor tiap kelas."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    id2label = model.config.id2label
    scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    pred_label = max(scores, key=scores.get)
    return pred_label, scores


def predict_classical_single(text, model_name, models, tfidf):
    """Prediksi sentimen untuk satu teks menggunakan model klasik (TF-IDF based)."""
    vec = tfidf.transform([text])
    model = models[model_name]
    pred = model.predict(vec)[0]
    scores = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        scores = dict(zip(model.classes_, proba))
    return pred, scores


def get_top_words(text_series, n=15, stopwords=None):
    """Ambil n kata paling sering muncul dari sebuah series teks."""
    stopwords = stopwords or set()
    words = []
    for text in text_series.astype(str):
        words.extend(w for w in re.findall(r"\b[a-zA-Z]{3,}\b", text.lower()) if w not in stopwords)
    return Counter(words).most_common(n)


# --- EKSEKUSI PEMUATAN DATA ---
df, test_df = load_data()
tfidf, classical_models = load_classical_models()
eval_results, summary_df = load_evaluation()
bert_tokenizer, bert_model = load_bert_model()

# Gabungkan hasil evaluasi BERT jika ada
if bert_tokenizer and bert_model and test_df is not None and eval_results is not None:
    if "Fine-tuned BERT" not in eval_results:
        st.warning("Menghitung ulang metrik untuk Fine-tuned BERT. Proses ini hanya berjalan sekali jika hasilnya sudah tersimpan.")
        bert_eval = calculate_bert_metrics(test_df, bert_tokenizer, bert_model)
        if bert_eval:
            eval_results["Fine-tuned BERT"] = bert_eval
            with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
                json.dump(eval_results, f, ensure_ascii=False, indent=4)

            new_row = pd.DataFrame([{"Model": "Fine-tuned BERT", "Akurasi": bert_eval["accuracy"]}])
            summary_df = pd.concat([summary_df, new_row], ignore_index=True).sort_values("Akurasi", ascending=False)
            summary_df.to_json(ACCURACY_SUMMARY_PATH, orient="records", indent=4, force_ascii=False)
    elif "Fine-tuned BERT" not in summary_df["Model"].values and "Fine-tuned BERT" in eval_results:
        bert_eval_from_file = eval_results["Fine-tuned BERT"]
        new_row = pd.DataFrame([{"Model": "Fine-tuned BERT", "Akurasi": bert_eval_from_file["accuracy"]}])
        summary_df = pd.concat([summary_df, new_row], ignore_index=True).sort_values("Akurasi", ascending=False)

# ============================================================
# SIDEBAR NAVIGASI
# ============================================================
st.sidebar.title("Analisis Sentimen BBM")

if df is None or classical_models is None or eval_results is None:
    st.warning("Beberapa komponen gagal dimuat. Pastikan pipeline training telah dijalankan.")
    st.stop()

page = st.sidebar.radio(
    "Pilih Halaman",
    ["Overview", "Eksplorasi Data", "Perbandingan Model", "Coba Sendiri", "Analisis Kesalahan"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dashboard ini menampilkan hasil analisis sentimen opini publik terhadap "
    "kebijakan BBM, dibangun dengan model klasik (TF-IDF) dan fine-tuned BERT."
)

# ============================================================
# HALAMAN 1: OVERVIEW
# ============================================================
if page == "Overview":
    st.title("Dashboard Analisis Sentimen Kebijakan BBM")
    st.markdown("Ringkasan hasil analisis sentimen publik terhadap isu BBM dari data media sosial.")

    col1, col2, col3, col4 = st.columns(4)
    total_data = len(df)
    total_positif = (df["sentiment_bert"] == "positif").sum()
    total_negatif = (df["sentiment_bert"] == "negatif").sum()
    total_netral = (df["sentiment_bert"] == "netral").sum()

    col1.metric("Total Data", f"{total_data:,}")
    col2.metric("Positif", f"{total_positif:,}", f"{total_positif/total_data*100:.1f}%")
    col3.metric("Negatif", f"{total_negatif:,}", f"{total_negatif/total_data*100:.1f}%")
    col4.metric("Netral", f"{total_netral:,}", f"{total_netral/total_data*100:.1f}%")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Distribusi Sentimen")
        sentiment_counts = df["sentiment_bert"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentimen", "Jumlah"]
        fig_pie = px.pie(
            sentiment_counts, names="Sentimen", values="Jumlah",
            color="Sentimen", color_discrete_map=SENTIMENT_COLORS, hole=0.4,
        )
        fig_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Model Terbaik")
        best_model_data = summary_df.iloc[0]
        st.success(f"**{best_model_data['Model']}** — Akurasi: **{best_model_data['Akurasi']*100:.2f}%**")

        fig_bar = px.bar(
            summary_df, x="Model", y="Akurasi", text_auto=".2%",
            color="Model", title="Perbandingan Akurasi Model",
        )
        fig_bar.update_layout(yaxis_tickformat=".0%", showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.subheader("Kata yang Paling Sering Muncul per Sentimen")

    id_stopwords = {
        "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "ada",
        "tidak", "juga", "akan", "saya", "kita", "kami", "atau", "pada", "karena",
        "jadi", "sudah", "belum", "bisa", "lagi", "kalau", "harus", "the",
    }
    tab_pos, tab_neg, tab_net = st.tabs(["Positif", "Negatif", "Netral"])
    text_col = "final_text_bert" if "final_text_bert" in df.columns else "text"

    for tab, sentiment, colorscale in [(tab_pos, "positif", "Greens"), (tab_neg, "negatif", "Reds"), (tab_net, "netral", "Greys")]:
        with tab:
            subset = df[df["sentiment_bert"] == sentiment][text_col]
            top_words = get_top_words(subset, n=15, stopwords=id_stopwords)
            if top_words:
                words_df = pd.DataFrame(top_words, columns=["Kata", "Frekuensi"])
                fig_words = px.bar(
                    words_df.sort_values("Frekuensi"), x="Frekuensi", y="Kata",
                    orientation="h", color="Frekuensi", color_continuous_scale=colorscale,
                )
                fig_words.update_layout(showlegend=False, coloraxis_showscale=False, height=450)
                st.plotly_chart(fig_words, use_container_width=True)
            else:
                st.info("Tidak ada data untuk kategori ini.")

# ============================================================
# HALAMAN 2: EKSPLORASI DATA
# ============================================================
elif page == "Eksplorasi Data":
    st.title("Eksplorasi Data")

    col_filter1, col_filter2 = st.columns([2, 1])
    with col_filter1:
        search_query = st.text_input("🔍 Cari kata/frasa dalam komentar", "")
    with col_filter2:
        sentiment_filter = st.multiselect(
            "Filter berdasarkan sentimen",
            options=df["sentiment_bert"].unique().tolist(),
            default=df["sentiment_bert"].unique().tolist(),
        )

    filtered_df = df[df["sentiment_bert"].isin(sentiment_filter)]
    text_col = "final_text_bert" if "final_text_bert" in df.columns else "text"
    if search_query.strip():
        filtered_df = filtered_df[filtered_df[text_col].astype(str).str.contains(search_query, case=False, na=False)]

    st.subheader(f"Data Komentar ({len(filtered_df):,} baris)")
    display_cols = [c for c in ["text", "final_text_bert", "sentiment_bert"] if c in filtered_df.columns]
    st.dataframe(filtered_df[display_cols], use_container_width=True, height=350)

    csv_data = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇Unduh data terfilter (CSV)",
        data=csv_data,
        file_name="data_sentimen_bbm_filtered.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.subheader("Word Cloud per Sentimen")

    def generate_wordcloud(text_series, title, colormap):
        text = " ".join(text_series.astype(str))
        if not text.strip():
            st.info(f"Tidak ada data untuk {title}")
            return
        wc = WordCloud(width=600, height=400, background_color="white", colormap=colormap).generate(text)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title)
        st.pyplot(fig)
        plt.close(fig)

    wc_col1, wc_col2, wc_col3 = st.columns(3)
    with wc_col1:
        pos_text = df[df["sentiment_bert"] == "positif"][text_col]
        generate_wordcloud(pos_text, "Sentimen Positif", "Greens")
    with wc_col2:
        neg_text = df[df["sentiment_bert"] == "negatif"][text_col]
        generate_wordcloud(neg_text, "Sentimen Negatif", "Reds")
    with wc_col3:
        net_text = df[df["sentiment_bert"] == "netral"][text_col]
        generate_wordcloud(net_text, "Sentimen Netral", "Greys")

    if test_df is not None and "confidence" in test_df.columns:
        st.markdown("---")
        st.subheader("Distribusi Confidence Prediksi BERT (Test Set)")
        fig_conf = px.histogram(
            test_df, x="confidence", nbins=30,
            color="predicted_sentiment_bert" if "predicted_sentiment_bert" in test_df.columns else None,
            color_discrete_map=SENTIMENT_COLORS,
            labels={"confidence": "Confidence Score"},
        )
        st.plotly_chart(fig_conf, use_container_width=True)
        st.caption(
            "Semakin ke kanan (mendekati 1.0), semakin yakin model terhadap prediksinya. "
            "Distribusi yang menumpuk di confidence rendah pada satu kelas bisa jadi indikasi "
            "kelas tersebut lebih sulit dibedakan oleh model."
        )

# ============================================================
# HALAMAN 3: PERBANDINGAN MODEL
# ============================================================
elif page == "Perbandingan Model":
    st.title("Perbandingan Performa Model")

    st.subheader("Tabel Ringkasan Akurasi")
    st.dataframe(summary_df.style.format({"Akurasi": "{:.2%}"}), use_container_width=True)

    st.markdown("---")
    selected_model = st.selectbox("Pilih model untuk detail evaluasi", list(eval_results.keys()))
    detail = eval_results[selected_model]

    tab_metrics, tab_cm, tab_radar = st.tabs(["Classification Report", "Confusion Matrix", "Radar Perbandingan"])

    with tab_metrics:
        st.metric("Akurasi", f"{detail['accuracy']*100:.2f}%")
        report_df = pd.DataFrame(detail["classification_report"]).transpose()
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

        per_class = report_df.loc[[l for l in detail["labels"] if l in report_df.index], ["precision", "recall", "f1-score"]]
        fig_perclass = px.bar(
            per_class.reset_index().melt(id_vars="index", var_name="Metrik", value_name="Skor"),
            x="index", y="Skor", color="Metrik", barmode="group",
            labels={"index": "Kelas Sentimen"},
            title=f"Precision / Recall / F1 per Kelas — {selected_model}",
        )
        fig_perclass.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(fig_perclass, use_container_width=True)

    with tab_cm:
        labels = detail["labels"]
        cm = np.array(detail["confusion_matrix"])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        show_normalized = st.checkbox("Tampilkan sebagai persentase (normalisasi per baris)", value=False)
        z_data = cm_norm if show_normalized else cm
        text_data = np.round(cm_norm * 100, 1).astype(str) if show_normalized else cm.astype(str)

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_data, x=labels, y=labels,
                text=text_data, texttemplate="%{text}" + ("%" if show_normalized else ""),
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(xaxis_title="Prediksi", yaxis_title="Aktual", height=450)
        fig_cm.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)

    with tab_radar:
        st.markdown("Bandingkan F1-score per kelas antar semua model sekaligus.")
        fig_radar = go.Figure()
        for model_name, model_detail in eval_results.items():
            report = model_detail["classification_report"]
            categories = [l for l in model_detail["labels"] if l in report]
            values = [report[c]["f1-score"] for c in categories]
            fig_radar.add_trace(go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]], name=model_name))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, height=500)
        st.plotly_chart(fig_radar, use_container_width=True)

# ============================================================
# HALAMAN 4: COBA SENDIRI (LIVE DEMO)
# ============================================================
elif page == "Coba Sendiri":
    st.title("Coba Prediksi Sentimen Sendiri")
    st.markdown("Masukkan kalimat/opini terkait BBM, lihat bagaimana tiap model mengklasifikasikannya secara langsung.")

    available_models = ["Fine-tuned BERT"] + list(classical_models.keys()) if bert_model else list(classical_models.keys())
    model_choice = st.selectbox("Pilih model", available_models)

    example_texts = [
        "Harga BBM naik lagi, rakyat kecil makin susah",
        "Subsidi BBM tepat sasaran, bagus untuk masyarakat",
        "Pemerintah mengumumkan harga BBM per 1 Januari",
    ]
    example_choice = st.selectbox("Atau pilih contoh kalimat", ["(tulis sendiri)"] + example_texts)
    default_text = "" if example_choice == "(tulis sendiri)" else example_choice

    user_text = st.text_area("Teks opini:", value=default_text, height=100, placeholder="Contoh: Kenaikan harga BBM sangat memberatkan...")

    if st.button("Prediksi Sentimen", type="primary"):
        if not user_text.strip():
            st.warning("Silakan masukkan teks terlebih dahulu.")
        else:
            with st.spinner("Menganalisis..."):
                if model_choice == "Fine-tuned BERT" and bert_model is not None:
                    pred_label, scores = predict_bert_single(user_text, bert_tokenizer, bert_model)
                else:
                    pred_label, scores = predict_classical_single(user_text, model_choice, classical_models, tfidf)

            color = SENTIMENT_COLORS.get(pred_label, "#333")
            st.markdown(
                f"### Hasil Prediksi: <span style='color:{color}'>{pred_label.upper()} </span>",
                unsafe_allow_html=True,
            )

            if scores:
                scores_df = pd.DataFrame(list(scores.items()), columns=["Sentimen", "Skor"]).sort_values("Skor", ascending=False)
                fig_scores = px.bar(
                    scores_df, x="Sentimen", y="Skor", color="Sentimen",
                    color_discrete_map=SENTIMENT_COLORS, text_auto=".1%",
                )
                fig_scores.update_layout(yaxis_range=[0, 1], showlegend=False, yaxis_tickformat=".0%")
                st.plotly_chart(fig_scores, use_container_width=True)

    st.caption(
        "Catatan: prediksi ini murni demonstrasi model yang sudah dilatih pada data historis. "
        "Model bisa saja keliru, terutama pada kalimat yang ambigu, sarkastik, atau di luar topik BBM."
    )

# ============================================================
# HALAMAN 5: ANALISIS KESALAHAN
# ============================================================
elif page == "Analisis Kesalahan":
    st.title("Analisis Kesalahan Prediksi (Error Analysis)")

    if test_df is None or "predicted_sentiment_bert" not in test_df.columns:
        st.warning(
            "Data prediksi test set belum tersedia. Jalankan `src/finetune_bert.py` terlebih dahulu "
            "supaya kolom `predicted_sentiment_bert` dan `confidence` tersedia di test_set.json."
        )
    else:
        errors_df = test_df[test_df["label"] != test_df["predicted_sentiment_bert"]].copy()
        st.markdown(
            f"Dari **{len(test_df):,}** data test, model salah memprediksi **{len(errors_df):,}** "
            f"({len(errors_df)/len(test_df)*100:.1f}%) di antaranya."
        )

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            actual_filter = st.multiselect(
                "Filter berdasarkan label sebenarnya", options=sorted(test_df["label"].unique()),
                default=sorted(test_df["label"].unique()),
            )
        with col_f2:
            sort_by_confidence = st.checkbox("Urutkan dari confidence tertinggi (kasus paling 'pede tapi salah')", value=True)

        view_df = errors_df[errors_df["label"].isin(actual_filter)]
        if "confidence" in view_df.columns and sort_by_confidence:
            view_df = view_df.sort_values("confidence", ascending=False)

        st.subheader(f"Contoh Kasus Salah Prediksi ({len(view_df):,} baris)")
        display_cols = [c for c in ["text", "label", "predicted_sentiment_bert", "confidence"] if c in view_df.columns]
        st.dataframe(
            view_df[display_cols].rename(
                columns={"label": "Label Sebenarnya", "predicted_sentiment_bert": "Prediksi Model", "confidence": "Confidence"}
            ),
            use_container_width=True,
            height=400,
        )

        st.markdown("---")
        st.subheader("Pola Kesalahan: Label Sebenarnya → Prediksi Model")
        error_pattern = errors_df.groupby(["label", "predicted_sentiment_bert"]).size().reset_index(name="Jumlah")
        error_pattern["Pola"] = error_pattern["label"] + " → " + error_pattern["predicted_sentiment_bert"]
        fig_pattern = px.bar(
            error_pattern.sort_values("Jumlah", ascending=True),
            x="Jumlah", y="Pola", orientation="h", color="Jumlah", color_continuous_scale="Reds",
        )
        fig_pattern.update_layout(coloraxis_showscale=False, height=400)
        st.plotly_chart(fig_pattern, use_container_width=True)
        st.caption(
            "Pola dengan jumlah terbanyak menunjukkan pasangan kelas yang paling sering tertukar oleh model — "
            "berguna untuk menentukan arah perbaikan data/model berikutnya."
        )