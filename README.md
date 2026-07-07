# Analisis Sentimen Kebijakan BBM 🇮🇩

Pipeline lengkap untuk analisis sentimen opini publik terhadap kebijakan Bahan Bakar Minyak (BBM) di Indonesia. Mencakup pembersihan teks, pelabelan otomatis menggunakan model Transformer (IndoBERT), pelatihan model machine learning klasik, fine-tuning model BERT, hingga visualisasi hasil lewat dashboard interaktif.

## 📊 Hasil & Performa Model

| Model | Akurasi |
|---|---|
| Logistic Regression | _isi dari accuracy_summary.json_ |
| Naive Bayes | _isi dari accuracy_summary.json_ |
| SVM | _isi dari accuracy_summary.json_ |
| **Fine-tuned BERT** | **0.8787** |

### Detail Fine-tuned BERT pada Test Set (2.416 sampel)

| Kelas | Precision | Recall | F1-score | Jumlah Sampel |
|---|---|---|---|---|
| Negatif | 0.90 | 0.90 | 0.90 | 1.221 |
| Netral | 0.91 | 0.88 | 0.89 | 927 |
| Positif | 0.70 | 0.77 | 0.73 | 268 |
| **Rata-rata (macro)** | **0.84** | **0.85** | **0.84** | 2.416 |

**Catatan analisis**: performa kelas "positif" lebih rendah dibanding dua kelas lainnya, terutama disebabkan oleh proporsi data yang jauh lebih sedikit (~11% dari total data). Beberapa strategi sudah diuji untuk mengatasi ini:
- *Weighted CrossEntropyLoss* untuk menyeimbangkan kontribusi tiap kelas saat training.
- Perbandingan beberapa strategi *model-selection* (F1-weighted vs eval_loss vs **F1-macro**) — F1-macro terpilih karena tidak bias terhadap kelas mayoritas.
- Pembatasan jumlah epoch berdasarkan bukti empiris untuk mencegah overfitting.


## 🖼️ Demo Dashboard

> _Tambahkan screenshot dashboard di sini, misal:_
> `![Dashboard Overview](./assets/dashboard-overview.png)`
> `![Perbandingan Model](./assets/dashboard-comparison.png)`

## Fitur Utama

- **Pembersihan Teks Tingkat Lanjut**: Membersihkan dan menormalisasi teks dari media sosial, termasuk slang, typo, emoji, dan singkatan.
- **Pelabelan Otomatis (Zero-Shot)**: Menggunakan [`w11wo/indonesian-roberta-base-sentiment-classifier`](https://huggingface.co/w11wo/indonesian-roberta-base-sentiment-classifier) dari Hugging Face untuk memberi label sentimen (positif, negatif, netral) pada data mentah secara otomatis.
- **Pelatihan Model Klasik**: Melatih dan membandingkan tiga model machine learning populer (SVM, Naive Bayes, Logistic Regression) menggunakan fitur TF-IDF.
- **Fine-tuning Model BERT**: Melakukan fine-tuning pada model BERT untuk klasifikasi sentimen yang lebih akurat, dengan penanganan class imbalance menggunakan weighted loss.
- **Pipeline Terstruktur**: Seluruh alur kerja dari data mentah hingga model jadi dapat dijalankan dengan satu perintah.
- **Sistem Logging Terpusat**: Implementasi logging standar industri yang konsisten di seluruh modul, memudahkan debugging dan pemantauan.
- **Dashboard Interaktif**: Dashboard Streamlit untuk eksplorasi data, visualisasi distribusi sentimen, dan perbandingan performa model.

## Struktur Proyek

```
analisis-sentimen-bbm/
├── data/
│   ├── raw/             # Tempat menyimpan data mentah (misal: Dataset_BBM.json)
│   └── processed/       # Hasil data yang sudah dibersihkan dan dilabeli
├── models/              # Model terlatih (.pkl), model BERT fine-tuned, dan hasil evaluasi (.json)
├── logs/                # Direktori untuk menyimpan file log aplikasi
├── notebooks/           # Notebook untuk eksplorasi dan prototyping (tidak untuk pipeline utama)
├── src/                 # Kode sumber utama proyek
│   ├── __init__.py
│   ├── app.py           # Kode sumber dashboard Streamlit
│   ├── config.py        # File konfigurasi terpusat untuk path, parameter, dan setup logging
│   ├── data_processing.py # Modul untuk pembersihan dan pelabelan data
│   ├── finetune_bert.py   # Modul untuk fine-tuning model BERT
│   ├── model_training.py  # Modul untuk training dan evaluasi model klasik
│   └── main.py          # Script utama untuk menjalankan keseluruhan pipeline
├── .gitignore           # Mengabaikan file yang tidak perlu di-commit
├── requirements.txt     # Daftar dependensi library Python
└── README.md            # File ini
```

## Sumber Data

Data mentah dikumpulkan melalui web scraping dari platform Twitter/X menggunakan [Apify](https://apify.com/), dengan kata kunci terkait kebijakan BBM di Indonesia. 

## Panduan Penggunaan

### 1. Persiapan Lingkungan

**a. Clone Repositori:**
```bash
git clone https://github.com/Athallah22/Analisis-Sentimen-BBM.git
cd Analisis-Sentimen-BBM
```

**b. Buat dan Aktifkan Virtual Environment (Direkomendasikan):**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

**c. Instal Dependensi:**
Pastikan Anda berada di direktori root proyek, lalu jalankan:
```bash
pip install -r requirements.txt
```

### 2. Siapkan Data Mentah

Letakkan file dataset mentah Anda (misalnya `Dataset_BBM.json`) di dalam folder `data/raw/`. Format file harus JSON dengan kolom `text` yang berisi komentar/opini yang akan dianalisis.

### 3. Menjalankan Pipeline Analisis Sentimen

Pipeline ini memiliki beberapa tahap yang dapat dijalankan secara terpisah atau berurutan.

#### a. Menjalankan Pipeline Lengkap (Pembersihan, Pelabelan, dan Training Model Klasik)

Perintah ini akan menjalankan semua langkah berikut:
1. **Pembersihan Data**: Data mentah dari `data/raw/Dataset_BBM.json` akan dibersihkan dan dinormalisasi.
2. **Pelabelan Sentimen**: Teks yang sudah dibersihkan akan dilabeli secara otomatis menggunakan model IndoBERT. Hasilnya akan disimpan di `data/processed/Data_BBM_Labeled_BERT.json`.
3. **Training Model Klasik**: Model SVM, Naive Bayes, dan Logistic Regression akan dilatih dan dievaluasi menggunakan data berlabel. Artefak model (vectorizer, model, hasil evaluasi) akan disimpan di folder `models/`.

```bash
python src/main.py
```
**Catatan**: Proses ini mungkin memakan waktu lama, terutama pada langkah pelabelan dan training, tergantung pada ukuran dataset dan spesifikasi hardware Anda.

#### b. Menjalankan Hanya Pelatihan Model Klasik

Jika data sudah pernah dilabeli (`Data_BBM_Labeled_BERT.json` sudah ada di `data/processed/`) dan Anda hanya ingin melatih ulang model klasik, gunakan flag `--skip-labeling`.
```bash
python src/main.py --skip-labeling
```

#### c. Fine-tuning Model BERT

Untuk melatih model BERT khusus Anda sendiri (yang akan memberikan performa terbaik), Anda perlu menjalankan script fine-tuning. Model BERT yang sudah di-fine-tune akan disimpan di `models/finetuned-bert-sentiment/`.

```bash
python src/finetune_bert.py
```
**Catatan**: Fine-tuning model BERT sangat intensif secara komputasi dan direkomendasikan untuk dijalankan pada lingkungan dengan GPU.

Model hasil fine-tuning juga tersedia di Hugging Face Hub: _tambahkan link setelah diunggah, misal `https://huggingface.co/<username>/finetuned-bert-sentiment-bbm`_

#### d. Menjalankan Dashboard Interaktif

Setelah pipeline utama (dan opsional fine-tuning BERT) berhasil dijalankan dan semua artefak (model, data olahan, hasil evaluasi) telah dibuat, Anda dapat menjalankan dashboard interaktif untuk menjelajahi hasil.

```bash
streamlit run src/app.py
```
Buka browser Anda dan akses alamat yang ditampilkan di terminal (biasanya `http://localhost:8501`).

**Fitur Dashboard (`src/app.py`):**
- **Overview**: Menampilkan statistik umum sentimen (jumlah positif, negatif, netral), distribusi sentimen dalam pie chart, dan model terbaik berdasarkan akurasi.
- **Eksplorasi Data**: Memungkinkan Anda untuk melihat contoh data, memfilter berdasarkan sentimen, dan menghasilkan Word Cloud untuk sentimen positif dan negatif.
- **Perbandingan Model**: Menampilkan tabel ringkasan akurasi dari semua model (klasik dan BERT fine-tuned), serta detail Classification Report dan Confusion Matrix untuk setiap model yang dipilih.

## Konfigurasi Lanjutan (`src/config.py`)

File `src/config.py` adalah pusat dari semua konfigurasi proyek. Anda dapat memodifikasi parameter berikut sesuai kebutuhan:

- **Path Data & Model**: Ubah lokasi default untuk data mentah, data yang diproses, model, dan log.
- **Konfigurasi Training**: Sesuaikan `test_size`, `random_state`, `tfidf_max_features`, dan `tfidf_ngram_range` untuk training model klasik.
- **Konfigurasi Pelabelan**: Ubah `indobert_model_name`, `batch_size`, dan `max_length` untuk proses pelabelan data dan fine-tuning BERT.
- **Logging**: Fungsi `setup_logging` dapat disesuaikan untuk mengubah level logging atau menambahkan handler logging lainnya.

## Logging Sistem

Proyek ini menggunakan sistem logging terpusat yang didefinisikan dalam `src/config.py`. Setiap modul akan mencatat informasinya ke konsol dan juga ke file log terpisah di direktori `logs/`. Ini memudahkan pelacakan eksekusi, identifikasi error, dan pemantauan performa pipeline.

## Batasan & Rencana Pengembangan

- Performa kelas "positif" masih di bawah kelas lain akibat data yang minoritas — rencana ke depan: augmentasi data atau eksperimen dengan focal loss.
- Dataset saat ini terbatas pada rentang waktu tertentu — belum diuji ketahanannya terhadap perubahan topik/opini dari waktu ke waktu (*concept drift*).

## Kontribusi

Kami sangat menyambut kontribusi! Jika Anda memiliki saran, perbaikan, atau menemukan bug, silakan buat *issue* atau *pull request* di repositori ini.
