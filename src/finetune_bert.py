import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)
import evaluate
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json

from config import (
    setup_logging,
    FINETUNED_BERT_PATH,
    LOGS_DIR,
    TEST_SET_PATH,
    TRAIN_SET_PATH,
    EVALUATION_RESULTS_PATH,
    ACCURACY_SUMMARY_PATH,
)

logger = setup_logging(__name__)

# --- Konfigurasi ---
MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"
OUTPUT_DIR = FINETUNED_BERT_PATH
RANDOM_STATE = 42

set_seed(RANDOM_STATE)

ACCURACY_METRIC = evaluate.load("accuracy")
F1_METRIC = evaluate.load("f1")


def check_gpu():
    """Memeriksa ketersediaan GPU dan mencetak informasinya."""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        logger.info("--- Status GPU ---")
        logger.info(f"GPU terdeteksi: Ya ({device_count} perangkat)")
        logger.info(f"GPU yang digunakan saat ini: Perangkat {current_device} - {device_name}")
        logger.info("Training akan berjalan di GPU.")
        logger.info("------------------\n")
        return torch.device("cuda")
    else:
        logger.info("--- Status GPU ---")
        logger.info("GPU tidak terdeteksi atau tidak terkonfigurasi dengan benar.")
        logger.info("PERINGATAN: Training akan berjalan di CPU, ini akan sangat lambat.")
        logger.info("------------------\n")
        return torch.device("cpu")


class WeightedLossTrainer(Trainer):
    """
    Custom Trainer yang menggunakan weighted CrossEntropyLoss untuk menangani
    ketidakseimbangan kelas.
    """

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.args.device) if class_weights is not None else None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def load_data_from_splits():
    """Memuat data dari train_set.json dan test_set.json yang sudah dibuat."""
    logger.info("Memuat data dari train_set.json dan test_set.json...")

    if not TRAIN_SET_PATH.exists():
        logger.error(f"File train set tidak ditemukan di {TRAIN_SET_PATH}. Jalankan `python src/main.py` terlebih dahulu.")
        raise FileNotFoundError(f"Missing train_set.json at {TRAIN_SET_PATH}")
    train_val_df = pd.read_json(TRAIN_SET_PATH)

    if not TEST_SET_PATH.exists():
        logger.error(f"File test set tidak ditemukan di {TEST_SET_PATH}. Jalankan `python src/main.py` terlebih dahulu.")
        raise FileNotFoundError(f"Missing test_set.json at {TEST_SET_PATH}")
    test_df = pd.read_json(TEST_SET_PATH)

    train_df, val_df = train_test_split(
        train_val_df, test_size=0.1, random_state=RANDOM_STATE, stratify=train_val_df["sentiment_bert"]
    )

    train_df = train_df.rename(columns={"final_text_bert": "text", "sentiment_bert": "label"})
    val_df = val_df.rename(columns={"final_text_bert": "text", "sentiment_bert": "label"})
    test_df = test_df.rename(columns={"final_text_bert": "text", "sentiment_bert": "label"})

    train_df.dropna(subset=["text", "label"], inplace=True)
    val_df.dropna(subset=["text", "label"], inplace=True)
    test_df.dropna(subset=["text", "label"], inplace=True)

    return train_df, val_df, test_df


def compute_metrics(eval_pred):
    """
    Menghitung metrik akurasi, F1-weighted, dan F1-macro.

    F1-macro dijadikan metric_for_best_model karena memberi bobot yang SAMA
    ke setiap kelas terlepas dari jumlah sampelnya. Ini penting di kasus kita:
    F1-weighted didominasi kelas mayoritas (negatif/netral), sehingga checkpoint
    yang "terbaik" menurut F1-weighted bisa saja adalah checkpoint yang justru
    buruk untuk kelas minoritas (positif) -- persis masalah yang kita temukan
    sebelumnya.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = ACCURACY_METRIC.compute(predictions=predictions, references=labels)["accuracy"]
    f1_weighted = F1_METRIC.compute(predictions=predictions, references=labels, average="weighted")["f1"]
    f1_macro = F1_METRIC.compute(predictions=predictions, references=labels, average="macro")["f1"]
    return {"accuracy": accuracy, "f1": f1_weighted, "f1_macro": f1_macro}


def main():
    device = check_gpu()
    use_fp16 = device.type == "cuda"

    # 1. Muat & Bagi Data dari file split yang sudah ada
    train_df, val_df, original_test_df = load_data_from_splits()
    test_df_for_saving = original_test_df.copy()

    # 2. Konversi & Buat Dataset
    labels_list = sorted(train_df["label"].unique())
    label2id = {label: i for i, label in enumerate(labels_list)}
    id2label = {i: label for i, label in enumerate(labels_list)}

    for name, df in [("validation", val_df), ("test", test_df_for_saving)]:
        unseen = set(df["label"].unique()) - set(label2id.keys())
        if unseen:
            logger.warning(
                f"Label pada set {name} tidak ditemukan di train set dan akan dibuang: {unseen}"
            )
            df.drop(df[df["label"].isin(unseen)].index, inplace=True)

    logger.info("Menghitung bobot kelas untuk mengatasi imbalance...")
    class_weights = compute_class_weight(
        "balanced",
        classes=np.array(labels_list),
        y=train_df["label"],
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
    logger.info(f"Bobot yang dihitung: {dict(zip(labels_list, class_weights))}")

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df_for_saving = test_df_for_saving.copy()

    train_df["label"] = train_df["label"].map(label2id)
    val_df["label"] = val_df["label"].map(label2id)
    test_df_for_saving["label"] = test_df_for_saving["label"].map(label2id)

    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    test_dataset = Dataset.from_pandas(test_df_for_saving)

    # 3. Tokenisasi
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=256)

    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True)
    tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

    # 4. Muat Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels_list), id2label=id2label, label2id=label2id
    )

    # 5. Konfigurasi Training
    # PERBAIKAN (berdasarkan 3 kali percobaan sebelumnya):
    # - num_train_epochs dikembalikan ke 3, sesuai bukti empiris bahwa epoch 3
    #   adalah titik terbaik (akurasi 0.8882 tercapai di sana, bukan di epoch
    #   1 atau epoch 6-10).
    # - metric_for_best_model diganti ke "f1_macro" (bukan "f1" weighted atau
    #   "eval_loss"). Weighted-F1 didominasi kelas mayoritas, eval_loss ternyata
    #   tidak selalu selaras dengan kualitas klasifikasi aktual (naik meski F1
    #   membaik). F1-macro memberi bobot sama ke tiap kelas termasuk kelas
    #   minoritas "positif", jadi checkpoint yang dipilih benar-benar yang
    #   paling seimbang performanya di semua kelas.
    # - weight_decay dikembalikan ke 0.05 (setelan yang menghasilkan run
    #   terbaik), bukan 0.1 yang terlalu agresif untuk 3 epoch saja.
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        warmup_steps=160,
        weight_decay=0.05,
        logging_dir=str(LOGS_DIR),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="tensorboard",
        fp16=use_fp16,
        seed=RANDOM_STATE,
    )

    # 6. Inisialisasi Trainer dengan Custom Class
    # PERBAIKAN: patience/threshold dilonggarkan kembali ke setelan awal
    # (patience=2, threshold=0.001). Karena epoch sudah dibatasi wajar ke 3,
    # risiko overfitting ekstrem jauh berkurang, jadi early stopping tidak
    # perlu seagresif sebelumnya -- cukup sebagai pengaman kalau training
    # tidak sengaja diperpanjang lagi di masa depan.
    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_val_dataset,
        compute_metrics=compute_metrics,
        class_weights=class_weights_tensor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.001)],
    )

    # 7. Mulai Training
    logger.info("\nMemulai fine-tuning dengan weighted loss...")
    trainer.train()

    logger.info("Riwayat evaluasi per epoch:")
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            logger.info(
                f"  epoch={entry.get('epoch'):.2f} eval_loss={entry['eval_loss']:.4f} "
                f"eval_f1={entry.get('eval_f1', float('nan')):.4f} "
                f"eval_f1_macro={entry.get('eval_f1_macro', float('nan')):.4f}"
            )

    # 8. Evaluasi Final
    logger.info("\nMengevaluasi model pada test set...")
    predictions_output = trainer.predict(tokenized_test_dataset)

    logits = torch.tensor(predictions_output.predictions)
    labels_true_encoded = predictions_output.label_ids

    probabilities = torch.softmax(logits, dim=1)
    confidence_scores, predicted_labels_idx = torch.max(probabilities, dim=1)

    predicted_labels_str = [id2label[idx.item()] for idx in predicted_labels_idx]
    labels_true_str = [id2label[idx.item()] for idx in labels_true_encoded]

    accuracy = accuracy_score(labels_true_str, predicted_labels_str)
    labels_unique = sorted(id2label.values())
    report = classification_report(
        labels_true_str, predicted_labels_str, labels=labels_unique, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(labels_true_str, predicted_labels_str, labels=labels_unique).tolist()

    bert_eval_results = {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": labels_unique,
    }

    logger.info(f"Akurasi Fine-tuned BERT pada Test Set: {accuracy:.4f}")

    try:
        with open(EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
            all_eval_results = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        all_eval_results = {}

    all_eval_results["Fine-tuned BERT"] = bert_eval_results
    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_eval_results, f, ensure_ascii=False, indent=4)
    logger.info(f"Hasil evaluasi Fine-tuned BERT disimpan di {EVALUATION_RESULTS_PATH}")

    try:
        summary_df = pd.read_json(ACCURACY_SUMMARY_PATH)
    except (FileNotFoundError, ValueError):
        summary_df = pd.DataFrame(columns=["Model", "Akurasi"])

    summary_df = summary_df[summary_df["Model"] != "Fine-tuned BERT"]
    new_row_summary = pd.DataFrame([{"Model": "Fine-tuned BERT", "Akurasi": accuracy}])
    summary_df = pd.concat([summary_df, new_row_summary], ignore_index=True)
    summary_df = summary_df.sort_values("Akurasi", ascending=False).reset_index(drop=True)

    summary_df.to_json(ACCURACY_SUMMARY_PATH, orient="records", indent=4, force_ascii=False)
    logger.info(f"Ringkasan akurasi diperbarui di {ACCURACY_SUMMARY_PATH}")

    final_test_output_df = original_test_df.loc[test_df_for_saving.index].copy()
    final_test_output_df["predicted_sentiment_bert"] = predicted_labels_str
    final_test_output_df["confidence"] = confidence_scores.numpy()

    final_test_output_df.to_json(TEST_SET_PATH, orient="records", force_ascii=False, indent=2)
    logger.info(f"Test set dengan prediksi dan confidence disimpan di {TEST_SET_PATH}")

    # 9. Simpan Model
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info(f"Model berhasil disimpan di {OUTPUT_DIR}")


if __name__ == "__main__":
    main()