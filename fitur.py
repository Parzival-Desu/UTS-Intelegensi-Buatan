import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURE_COLUMNS = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315_of_diluted_wines",
    "proline",
]

TARGET_COLUMN = "kultivar"


def audit_dataset(df: pd.DataFrame) -> dict:
    """Melakukan audit awal dataset: dimensi, duplikat, missing value, dan nilai tidak wajar."""
    feature_df = df.drop(columns=[TARGET_COLUMN], errors="ignore")
    non_positive_counts = {
        col: int((feature_df[col] <= 0).sum())
        for col in feature_df.columns
        if (feature_df[col] <= 0).sum() > 0
    }

    return {
        "jumlah_baris": int(df.shape[0]),
        "jumlah_kolom": int(df.shape[1]),
        "jumlah_duplikat": int(df.duplicated().sum()),
        "missing_per_kolom": df.isnull().sum().to_dict(),
        "nilai_tidak_wajar_non_positif": non_positive_counts,
        "distribusi_target": df[TARGET_COLUMN].value_counts().to_dict()
        if TARGET_COLUMN in df.columns
        else {},
    }


def analisis_korelasi_train(X_train: pd.DataFrame, threshold: float = 0.55) -> pd.DataFrame:
    """Menghitung pasangan fitur berkorelasi tinggi secara eksklusif pada data train."""
    corr_matrix = X_train.corr()
    pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if abs(val) >= threshold:
                pairs.append(
                    {
                        "fitur_1": cols[i],
                        "fitur_2": cols[j],
                        "korelasi": round(float(val), 4),
                        "abs_korelasi": round(float(abs(val)), 4),
                    }
                )
    return (
        pd.DataFrame(pairs)
        .sort_values(by="abs_korelasi", ascending=False)
        .reset_index(drop=True)
    )


class WineFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer feature engineering untuk dataset kimia anggur:
    1. Imputasi defensif berbasis median data train jika terdapat nilai kosong saat inference.
    2. Pembuatan tiga fitur rasio dari pasangan fitur berkorelasi tinggi.
    3. Penghapusan fitur redundan (total_phenols) karena multikolinearitas tinggi dengan flavanoids.
    """

    def __init__(self, drop_redundant: bool = True):
        self.drop_redundant = drop_redundant

    def fit(self, X: pd.DataFrame, y=None):
        X_df = self._ensure_dataframe(X)
        self.medians_ = X_df.median(numeric_only=True).to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = self._ensure_dataframe(X).copy()

        for col, median_val in self.medians_.items():
            if col in X_out.columns:
                X_out[col] = X_out[col].fillna(median_val)

        eps = 1e-6
        # Rasio 1: Proporsi flavonoid terhadap total senyawa fenolik (korelasi train r = 0.8609)
        X_out["flavanoid_to_phenol_ratio"] = X_out["flavanoids"] / (
            X_out["total_phenols"] + eps
        )

        # Rasio 2: Indeks kepekatan warna terhadap rona warna anggur (korelasi train r = -0.5522)
        X_out["color_to_hue_ratio"] = X_out["color_intensity"] / (X_out["hue"] + eps)

        # Rasio 3: Perbandingan kadar alkohol terhadap kandungan prolin (korelasi train r = 0.6207)
        X_out["alcohol_to_proline_ratio"] = X_out["alcohol"] / (X_out["proline"] + eps)

        if self.drop_redundant:
            # total_phenols dibuang karena berkorelasi sangat tinggi dengan flavanoids (r = 0.8609)
            # serta informasinya sudah terwakili oleh flavanoids dan flavanoid_to_phenol_ratio
            X_out = X_out.drop(columns=["total_phenols"], errors="ignore")

        self.output_features_ = list(X_out.columns)
        return X_out

    @staticmethod
    def _ensure_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
