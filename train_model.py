"""
train_model.py
==============
Pelatihan dan evaluasi model klasifikasi kondisi ruangan (Smart Environment).

Dataset : dataset_smart_environment.csv
Fitur   : temperature, humidity, air_quality_ppm
Target  : condition (Nyaman / Kurang Nyaman / Buruk)

Output:
- evaluation_report.txt      : ringkasan lengkap evaluasi 3 model
- model_evaluation.png       : confusion matrix & feature importance model terbaik
- model_environment.joblib   : model terbaik beserta metadata
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # backend non-interaktif agar aman di server/headless
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset_smart_environment.csv"
MODEL_PATH = BASE_DIR / "model_environment.joblib"
REPORT_PATH = BASE_DIR / "evaluation_report.txt"
PLOT_PATH = BASE_DIR / "model_evaluation.png"

FEATURES = ["temperature", "humidity", "air_quality_ppm"]
TARGET = "condition"
CLASS_LABELS = ["Nyaman", "Kurang Nyaman", "Buruk"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_NAMES = ["Nyaman", "Kurang Nyaman", "Buruk"]


def build_models() -> dict[str, object]:
    """Membangun tiga model klasifikasi yang akan dibandingkan."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        # KNN wajib memakai StandardScaler di dalam Pipeline agar jarak fitur adil.
        "KNN": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def get_feature_importance(model, X_test, y_test) -> tuple[pd.Series, str]:
    """
    Mengambil feature importance dari model terbaik.

    Model berbasis pohon memakai `feature_importances_`. Jika model terbaik
    bukan pohon (mis. KNN), dipakai permutation importance pada data uji.
    """
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        source = "feature_importances_ (model berbasis pohon)"
    else:
        result = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=RANDOM_STATE,
            scoring="accuracy",
        )
        values = result.importances_mean
        source = "permutation importance pada data uji (model bukan berbasis pohon)"

    series = pd.Series(values, index=FEATURES, name="importance").sort_values(
        ascending=False
    )
    return series, source


def main() -> None:
    report_lines: list[str] = []

    def log(message: str = "") -> None:
        """Cetak ke konsol sekaligus tampung untuk evaluation_report.txt."""
        print(message)
        report_lines.append(message)

    log("=" * 78)
    log("LAPORAN EVALUASI MODEL - SMART ENVIRONMENT CLASSIFICATION")
    log("=" * 78)
    log(f"Waktu pelatihan : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Dataset         : {DATASET_PATH.name}")
    log()

    # ------------------------------------------------------------------ #
    # 1. Load & validasi dataset
    # ------------------------------------------------------------------ #
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Kolom dataset tidak lengkap: {missing_columns}")

    log("-" * 78)
    log("1. INFORMASI DATASET")
    log("-" * 78)
    log(f"Jumlah baris    : {len(df)}")
    log(f"Jumlah kolom    : {len(df.columns)}")
    log(f"Kolom           : {', '.join(df.columns)}")
    log(f"Fitur (X)       : {', '.join(FEATURES)}")
    log(f"Target (y)      : {TARGET}")
    log()

    log("Tipe data:")
    for col, dtype in df.dtypes.items():
        log(f"  - {col:<18}: {dtype}")
    log()

    missing = df.isna().sum()
    log("Pemeriksaan missing values:")
    for col, count in missing.items():
        status = "OK" if count == 0 else "PERLU DITANGANI"
        log(f"  - {col:<18}: {count} missing value ({status})")
    log(f"Total missing values: {int(missing.sum())}")
    log(f"Jumlah data duplikat: {int(df.duplicated().sum())}")
    log()

    # Jika ada missing value, baris tersebut dibuang agar model tetap valid.
    if missing.sum() > 0:
        before = len(df)
        df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
        log(f"Baris dengan missing value dibuang: {before - len(df)} baris.")
        log()

    log("Distribusi kelas target:")
    class_counts = df[TARGET].value_counts().reindex(CLASS_LABELS)
    for label, count in class_counts.items():
        percentage = count / len(df) * 100
        log(f"  - {label:<15}: {int(count):>4} data ({percentage:.1f}%)")
    log(f"  Total          : {len(df):>4} data")
    log()

    log("Statistik deskriptif fitur:")
    desc = df[FEATURES].describe().T
    desc["range"] = desc["max"] - desc["min"]
    log(desc.round(2).to_string())
    log()

    # ------------------------------------------------------------------ #
    # 2. Split data 80:20 (stratified)
    # ------------------------------------------------------------------ #
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    log("-" * 78)
    log("2. PEMBAGIAN DATA (TRAIN / TEST)")
    log("-" * 78)
    log(f"Rasio split     : 80% train / 20% test")
    log(f"random_state    : {RANDOM_STATE}")
    log(f"stratify        : y (proporsi kelas dijaga)")
    log(f"Data train      : {len(X_train)} baris")
    log(f"Data test       : {len(X_test)} baris")
    log()
    log("Distribusi kelas data train:")
    for label, count in y_train.value_counts().reindex(CLASS_LABELS).items():
        log(f"  - {label:<15}: {int(count)}")
    log("Distribusi kelas data test:")
    for label, count in y_test.value_counts().reindex(CLASS_LABELS).items():
        log(f"  - {label:<15}: {int(count)}")
    log()

    # ------------------------------------------------------------------ #
    # 3. Pelatihan & evaluasi tiga model
    # ------------------------------------------------------------------ #
    models = build_models()
    results: dict[str, dict] = {}

    log("-" * 78)
    log("3. HASIL PELATIHAN & EVALUASI MODEL")
    log("-" * 78)

    for name, model in models.items():
        print(f"[INFO] Melatih model {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
        clf_report = classification_report(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
            target_names=TARGET_NAMES,
            digits=4,
            zero_division=0,
        )

        results[name] = {
            "model": model,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "confusion_matrix": cm,
            "classification_report": clf_report,
            "y_pred": y_pred,
        }

        log(f"\n>>> MODEL: {name}")
        log(f"Accuracy        : {accuracy:.4f} ({accuracy * 100:.2f}%)")
        log(f"Macro F1-Score  : {macro_f1:.4f}")
        log("Classification Report:")
        for line in clf_report.rstrip().splitlines():
            log(f"    {line}")
        log("Confusion Matrix (baris = aktual, kolom = prediksi):")
        header = "    " + " " * 16 + "".join(f"{lab:>15}" for lab in CLASS_LABELS)
        log(header)
        for label, row in zip(CLASS_LABELS, cm):
            row_text = "".join(f"{int(val):>15}" for val in row)
            log(f"    {label:<16}{row_text}")
        log("-" * 78)

    # ------------------------------------------------------------------ #
    # 4. Perbandingan model & pemilihan model terbaik
    # ------------------------------------------------------------------ #
    comparison = pd.DataFrame(
        {
            "Model": list(results.keys()),
            "Accuracy": [results[m]["accuracy"] for m in results],
            "Macro F1": [results[m]["macro_f1"] for m in results],
        }
    )

    # Prioritas: Macro F1 tertinggi, lalu Accuracy tertinggi sebagai tie-breaker.
    best_name = max(
        results,
        key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]),
    )
    best = results[best_name]

    log()
    log("-" * 78)
    log("4. PERBANDINGAN MODEL")
    log("-" * 78)
    comparison_display = comparison.copy()
    comparison_display["Accuracy"] = comparison_display["Accuracy"].map(
        lambda value: f"{value:.4f} ({value * 100:.2f}%)"
    )
    comparison_display["Macro F1"] = comparison_display["Macro F1"].map(
        lambda value: f"{value:.4f}"
    )
    log(comparison_display.to_string(index=False))
    log()
    log(f"Model terbaik   : {best_name}")
    log(f"Alasan          : Macro F1-Score tertinggi "
        f"({best['macro_f1']:.4f}), accuracy {best['accuracy']:.4f} "
        f"({best['accuracy'] * 100:.2f}%).")
    log()

    # ------------------------------------------------------------------ #
    # 5. Feature importance model terbaik
    # ------------------------------------------------------------------ #
    importance, importance_source = get_feature_importance(
        best["model"], X_test, y_test
    )

    log("-" * 78)
    log("5. FEATURE IMPORTANCE MODEL TERBAIK")
    log("-" * 78)
    log(f"Sumber perhitungan: {importance_source}")
    for feature, value in importance.items():
        log(f"  - {feature:<20}: {value:.4f}")
    most_important = importance.index[0]
    log()
    log(f"Fitur paling berpengaruh: {most_important}.")
    log("Catatan: fitur dengan nilai importance lebih tinggi paling berkontribusi")
    log("terhadap keputusan model dalam menentukan kondisi ruangan.")
    log()

    # ------------------------------------------------------------------ #
    # 6. Simpan model terbaik
    # ------------------------------------------------------------------ #
    artifact = {
        "model": best["model"],
        "model_name": best_name,
        "features": FEATURES,
        "classes": [str(label) for label in best["model"].classes_],
        "target": TARGET,
        "accuracy": float(best["accuracy"]),
        "macro_f1": float(best["macro_f1"]),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": DATASET_PATH.name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump(artifact, MODEL_PATH)

    log("-" * 78)
    log("6. FILE OUTPUT")
    log("-" * 78)
    log(f"Model terbaik disimpan : {MODEL_PATH.name}")
    log(f"Laporan evaluasi       : {REPORT_PATH.name}")
    log(f"Visualisasi            : {PLOT_PATH.name}")

    # ------------------------------------------------------------------ #
    # 7. Visualisasi: confusion matrix & feature importance
    # ------------------------------------------------------------------ #
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(
        f"Evaluasi Model Terbaik: {best_name}\n"
        f"Accuracy = {best['accuracy'] * 100:.2f}% | "
        f"Macro F1 = {best['macro_f1']:.4f}",
        fontsize=14,
        fontweight="bold",
    )

    sns.heatmap(
        best["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ax=axes[0],
        annot_kws={"size": 14, "fontweight": "bold"},
    )
    axes[0].set_title("Confusion Matrix (Data Uji)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Prediksi", fontsize=11)
    axes[0].set_ylabel("Aktual", fontsize=11)

    importance_sorted = importance.sort_values(ascending=True)
    colors = sns.color_palette("viridis", n_colors=len(importance_sorted))
    axes[1].barh(
        importance_sorted.index,
        importance_sorted.values,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
    )
    axes[1].set_title(
        f"Feature Importance ({best_name})", fontsize=12, fontweight="bold"
    )
    axes[1].set_xlabel("Tingkat Kepentingan", fontsize=11)
    axes[1].set_ylabel("Fitur", fontsize=11)
    for index, value in enumerate(importance_sorted.values):
        axes[1].text(
            value,
            index,
            f"  {value:.4f}",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    max_value = max(float(importance_sorted.max()), 1e-9)
    axes[1].set_xlim(0, max_value * 1.25)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # 8. Tulis laporan lengkap ke evaluation_report.txt
    # ------------------------------------------------------------------ #
    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    log()
    log("=" * 78)
    log("SELESAI - Pelatihan berhasil.")
    log("=" * 78)


if __name__ == "__main__":
    main()
