from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Pastikan class custom transformer terimpor agar joblib.load mengenali definisinya
from fitur import WineFeatureEngineer  # noqa: F401

st.set_page_config(
    page_title="Klasifikasi Kultivar Anggur - UTS AI",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_wine.joblib"


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def main():
    st.title("Klasifikasi Kultivar Anggur dari Analisis Kimia")
    st.caption(
        "Kasus 1 UTS Intelegensi Buatan | Rayhan Khadafi (NIM: 23552011002) - TIF RP 23D"
    )

    artifact = load_artifact()
    if artifact is None:
        st.error(
            "File model 'models/model_wine.joblib' belum ditemukan. "
            "Jalankan perintah `python latih.py` terlebih dahulu."
        )
        st.stop()

    pipeline = artifact["pipeline"]
    raw_features = artifact["raw_features"]
    classes = artifact["target_classes"]
    feature_stats = artifact["feature_stats"]
    sample_presets = artifact["sample_presets"]
    test_metrics = artifact["test_metrics"]

    tab_prediksi, tab_evaluasi = st.tabs(["Prediksi Kultivar", "Metrik Evaluasi & Pipeline"])

    with tab_prediksi:
        st.subheader("Input Parameter Kimia Sampel Anggur")
        st.write(
            "Pilih preset sampel dari data latih atau masukkan nilai pengukuran kimia secara manual:"
        )

        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
        if "input_values" not in st.session_state:
            st.session_state["input_values"] = {
                col: feature_stats[col]["median"] for col in raw_features
            }

        with col_btn1:
            if st.button("Reset Nilai Median"):
                st.session_state["input_values"] = {
                    col: feature_stats[col]["median"] for col in raw_features
                }
        with col_btn2:
            if st.button("Sampel Kultivar A"):
                st.session_state["input_values"] = sample_presets["Kultivar A"].copy()
        with col_btn3:
            if st.button("Sampel Kultivar B"):
                st.session_state["input_values"] = sample_presets["Kultivar B"].copy()
        with col_btn4:
            if st.button("Sampel Kultivar C"):
                st.session_state["input_values"] = sample_presets["Kultivar C"].copy()

        with st.form("form_prediksi_wine"):
            cols = st.columns(3)
            user_input = {}
            for idx, feat in enumerate(raw_features):
                stats = feature_stats[feat]
                default_val = float(st.session_state["input_values"].get(feat, stats["median"]))
                with cols[idx % 3]:
                    user_input[feat] = st.number_input(
                        label=feat,
                        min_value=0.0,
                        max_value=float(stats["max"] * 2.0),
                        value=default_val,
                        step=float(stats["step"]),
                        format="%.4f" if stats["step"] < 1.0 else "%.1f",
                    )

            submitted = st.form_submit_button("Prediksi Kultivar", type="primary")

        if submitted:
            st.session_state["input_values"] = user_input.copy()
            input_df = pd.DataFrame([user_input])[raw_features]

            prediksi = pipeline.predict(input_df)[0]
            probabilitas = pipeline.predict_proba(input_df)[0]

            st.divider()
            res_col1, res_col2 = st.columns([1, 2])

            with res_col1:
                st.metric(label="Hasil Prediksi Kultivar", value=prediksi)
                max_prob = float(max(probabilitas)) * 100
                st.metric(label="Tingkat Keyakinan (Probabilitas)", value=f"{max_prob:.2f}%")

            with res_col2:
                prob_df = pd.DataFrame(
                    {
                        "Kultivar": classes,
                        "Probabilitas (%)": [round(float(p) * 100, 2) for p in probabilitas],
                    }
                ).set_index("Kultivar")
                st.write("**Distribusi Probabilitas Antar Kelas:**")
                st.bar_chart(prob_df)
                st.dataframe(prob_df.T, use_container_width=True)

    with tab_evaluasi:
        st.subheader(f"Performa Model Terpilih: {artifact['best_model_name']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{test_metrics['accuracy'] * 100:.2f}%")
        m2.metric("Macro F1-Score", f"{test_metrics['f1_macro']:.4f}")
        m3.metric("Macro Precision", f"{test_metrics['precision_macro']:.4f}")
        m4.metric("ROC-AUC (OvR)", f"{test_metrics['roc_auc_ovr']:.4f}")

        st.markdown("#### 1. Perbandingan Cross-Validation (5-Fold Stratified pada Data Train)")
        cv_df = pd.DataFrame(artifact["cv_comparison"])
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

        col_cm, col_rep = st.columns(2)
        with col_cm:
            st.markdown("#### 2. Confusion Matrix (Data Test)")
            cm_df = pd.DataFrame(
                artifact["confusion_matrix"],
                index=[f"Aktual: {c}" for c in classes],
                columns=[f"Prediksi: {c}" for c in classes],
            )
            st.dataframe(cm_df, use_container_width=True)

        with col_rep:
            st.markdown("#### 3. Detail Classification Report (Data Test)")
            rep_df = pd.DataFrame(artifact["classification_report"]).T
            st.dataframe(rep_df.round(4), use_container_width=True)

        st.markdown("#### 4. Ringkasan Feature Engineering & Pipeline")
        st.write(f"- **Fitur Input Mentah:** {len(raw_features)} kolom")
        st.write(
            "- **Fitur Rasio Baru:** `flavanoid_to_phenol_ratio`, `color_to_hue_ratio`, `alcohol_to_proline_ratio`"
        )
        st.write(
            f"- **Fitur Dibuang:** `{', '.join(artifact['dropped_features'])}` "
            "(multikolinearitas tinggi dengan `flavanoids`, r = 0.8609)"
        )
        st.write(
            f"- **Fitur Akhir Masuk Scaler ({len(artifact['engineered_features'])} fitur):** "
            f"`{', '.join(artifact['engineered_features'])}`"
        )


if __name__ == "__main__":
    main()
