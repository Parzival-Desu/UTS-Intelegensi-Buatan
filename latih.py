from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fitur import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    WineFeatureEngineer,
    analisis_korelasi_train,
    audit_dataset,
)


def main():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "dataset" / "kasus01_wine.csv"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_output_path = models_dir / "model_wine.joblib"

    # 1. Muat dataset & lakukan audit awal
    df = pd.read_csv(data_path)
    audit_info = audit_dataset(df)
    print("=== AUDIT DATASET ===")
    print(f"Dimensi: {audit_info['jumlah_baris']} baris x {audit_info['jumlah_kolom']} kolom")
    print(f"Duplikat: {audit_info['jumlah_duplikat']}")
    print(f"Total Missing Values: {sum(audit_info['missing_per_kolom'].values())}")
    print(f"Distribusi Target: {audit_info['distribusi_target']}\n")

    # 2. Pisahkan fitur dan target, lalu lakukan train-test split SEBELUM preprocessing
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Ukuran Data Train: {X_train.shape[0]} | Ukuran Data Test: {X_test.shape[0]}\n")

    # 3. Analisis korelasi hanya pada data train
    corr_pairs = analisis_korelasi_train(X_train, threshold=0.55)
    print("=== PASANGAN FITUR BERKORELASI TINGGI (TRAIN SET) ===")
    print(corr_pairs.to_string(index=False))
    print()

    # 4. Definisikan kandidat model dengan Pipeline (Feature Engineering + StandardScaler + Classifier)
    kandidat_model = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "roc_auc_ovr": "roc_auc_ovr",
    }

    cv_results_summary = []
    pipelines = {}

    print("=== HASIL 5-FOLD STRATIFIED CROSS-VALIDATION (TRAIN SET) ===")
    for nama_model, classifier in kandidat_model.items():
        pipe = Pipeline(
            [
                ("feature_engineering", WineFeatureEngineer(drop_redundant=True)),
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        summary_row = {
            "Model": nama_model,
            "CV_Accuracy_Mean": round(float(scores["test_accuracy"].mean()), 4),
            "CV_Accuracy_Std": round(float(scores["test_accuracy"].std()), 4),
            "CV_Precision_Macro": round(float(scores["test_precision_macro"].mean()), 4),
            "CV_Recall_Macro": round(float(scores["test_recall_macro"].mean()), 4),
            "CV_F1_Macro": round(float(scores["test_f1_macro"].mean()), 4),
            "CV_ROC_AUC_OvR": round(float(scores["test_roc_auc_ovr"].mean()), 4),
        }
        cv_results_summary.append(summary_row)
        pipelines[nama_model] = pipe
        print(
            f"{nama_model:20s} | Acc: {summary_row['CV_Accuracy_Mean']:.4f} "
            f"(+/- {summary_row['CV_Accuracy_Std']:.4f}) | "
            f"F1-Macro: {summary_row['CV_F1_Macro']:.4f} | "
            f"ROC-AUC: {summary_row['CV_ROC_AUC_OvR']:.4f}"
        )

    # 5. Pilih model terbaik berdasarkan skor CV F1-Macro tertinggi
    cv_df = pd.DataFrame(cv_results_summary).sort_values(
        by=["CV_F1_Macro", "CV_Accuracy_Mean"], ascending=False
    )
    best_model_name = cv_df.iloc[0]["Model"]
    best_pipeline = pipelines[best_model_name]
    print(f"\nModel Terpilih Berdasarkan CV: {best_model_name}")

    # 6. Latih model terbaik pada seluruh X_train dan evaluasi SATU KALI pada X_test
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)
    classes = list(best_pipeline.classes_)

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "roc_auc_ovr": round(
            float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")), 4
        ),
    }
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cls_report = classification_report(y_test, y_pred, output_dict=True)

    print("\n=== EVALUASI FINAL (1X PADA DATA TEST) ===")
    for k, v in test_metrics.items():
        print(f"{k:18s}: {v:.4f}")
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm, index=classes, columns=classes))

    # 7. Siapkan statistik default & sampel contoh dari data train untuk UI Streamlit
    feature_stats = {}
    for col in RAW_FEATURE_COLUMNS:
        feature_stats[col] = {
            "min": round(float(X_train[col].min()), 4),
            "max": round(float(X_train[col].max()), 4),
            "median": round(float(X_train[col].median()), 4),
            "step": 0.01 if X_train[col].max() < 50 else 1.0,
        }

    sample_presets = {}
    for label in classes:
        contoh_baris = X_train[y_train == label].iloc[0].to_dict()
        sample_presets[label] = {k: round(float(v), 4) for k, v in contoh_baris.items()}

    # 8. Simpan pipeline lengkap + metadata dengan joblib
    artifact = {
        "pipeline": best_pipeline,
        "best_model_name": best_model_name,
        "raw_features": RAW_FEATURE_COLUMNS,
        "engineered_features": best_pipeline.named_steps["feature_engineering"].output_features_,
        "dropped_features": ["total_phenols"],
        "target_classes": classes,
        "audit_info": audit_info,
        "correlation_pairs": corr_pairs.to_dict(orient="records"),
        "cv_comparison": cv_df.to_dict(orient="records"),
        "test_metrics": test_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "feature_stats": feature_stats,
        "sample_presets": sample_presets,
    }

    joblib.dump(artifact, model_output_path)
    print(f"\nArtifact model berhasil disimpan ke: {model_output_path.relative_to(base_dir)}")


if __name__ == "__main__":
    main()
