"""
Build compact, anonymized SHAP background summaries and global cohort feature-importance
artifacts (models/shap_reference.pkl) strictly from training data splits (random_state=42).
Does NOT retrain or modify any production models and does NOT store patient records.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from xai.breast_cancer_explanation import build_bc_global_summary_dict
from xai.diabetes_explanation import _resolve_transformed_metadata, build_diabetes_global_summary_dict
from xai.heart_explanation import build_heart_global_summary_dict
from xai.shap_explainer import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, SHAP_REFERENCE_FILENAME


def build_shap_reference(models_dir=None, data_dir=None):
    mdir = models_dir or DEFAULT_MODELS_DIR
    ddir = data_dir or DEFAULT_DATA_DIR

    # 1. Heart Disease (Logistic Regression + StandardScaler, 80/20 unstratified split)
    heart_model = joblib.load(os.path.join(mdir, "best_model.pkl"))
    heart_scaler = joblib.load(os.path.join(mdir, "scaler.pkl"))
    heart_cols = list(joblib.load(os.path.join(mdir, "feature_columns.pkl")))
    heart_info = joblib.load(os.path.join(mdir, "model_info.pkl"))
    df_heart = pd.read_csv(os.path.join(PROJECT_ROOT, "Heart_Disease_Cleaned.csv")).dropna()
    X_h = df_heart[heart_cols]
    y_h = df_heart["Heart Disease"]
    X_h_train, _, _, _ = train_test_split(X_h, y_h, test_size=0.2, random_state=42)
    X_h_train_scaled = np.asarray(heart_scaler.transform(X_h_train), dtype=float)
    n_heart_centroids = min(40, len(X_h_train_scaled))
    km_heart = KMeans(n_clusters=n_heart_centroids, random_state=42, n_init=10).fit(X_h_train_scaled)
    heart_bg_data = np.asarray(km_heart.cluster_centers_, dtype=float)
    heart_bg_weights = np.bincount(km_heart.labels_, minlength=n_heart_centroids).astype(int)
    heart_weighted_bg = np.repeat(heart_bg_data, heart_bg_weights, axis=0)
    exp_h = shap.LinearExplainer(
        heart_model,
        shap.maskers.Independent(heart_weighted_bg, max_samples=len(heart_weighted_bg)),
    )
    sv_h_raw = exp_h.shap_values(X_h_train_scaled)
    sv_h = np.asarray(sv_h_raw, dtype=float)
    if sv_h.ndim == 3:
        sv_h = sv_h[:, :, list(heart_model.classes_).index(1)]
    heart_global = build_heart_global_summary_dict(
        heart_cols,
        X_h_train_scaled,
        sv_h,
        model_name=heart_info.get("model_name", "Logistic Regression"),
    )

    # 2. Diabetes (ColumnTransformer + RandomForest, 80/20 stratified split)
    diab_pipe = joblib.load(os.path.join(mdir, "diabetes_pipeline.pkl"))
    diab_cols = list(joblib.load(os.path.join(mdir, "diabetes_feature_columns.pkl")))
    diab_info = joblib.load(os.path.join(mdir, "diabetes_model_info.pkl"))
    diab_csv = os.path.join(ddir, "diabetes.csv")
    if not os.path.exists(diab_csv):
        diab_csv = os.path.join(PROJECT_ROOT, "diabetes.csv")
    df_diab = pd.read_csv(diab_csv)
    X_d = df_diab[diab_cols]
    y_d = df_diab["Outcome"]
    X_d_train, _, _, _ = train_test_split(X_d, y_d, test_size=0.2, random_state=42, stratify=y_d)
    prep_d = diab_pipe.named_steps["preprocessor"]
    clf_d = diab_pipe.named_steps["classifier"]
    pos_d = list(clf_d.classes_).index(1)
    transformed_cols_d, _ = _resolve_transformed_metadata(prep_d, diab_cols)
    X_d_train_t = np.asarray(prep_d.transform(X_d_train), dtype=float)
    exp_d = shap.TreeExplainer(clf_d)
    sv_d_raw = exp_d.shap_values(X_d_train_t)
    sv_d = np.asarray(sv_d_raw, dtype=float)[:, :, pos_d] if np.asarray(sv_d_raw).ndim == 3 else np.asarray(sv_d_raw[pos_d], dtype=float)
    diab_global = build_diabetes_global_summary_dict(
        transformed_cols_d,
        X_d_train_t,
        sv_d,
        model_name=diab_info.get("model_name", "Random Forest Classifier (Balanced)"),
    )

    # 3. Breast Cancer (StandardScaler + RBF SVC, 80/20 stratified split)
    bc_pipe = joblib.load(os.path.join(mdir, "breast_cancer_pipeline.pkl"))
    bc_cols = list(joblib.load(os.path.join(mdir, "breast_cancer_feature_columns.pkl")))
    bc_info = joblib.load(os.path.join(mdir, "breast_cancer_model_info.pkl"))
    raw_bc = load_breast_cancer()
    y_b = np.where(raw_bc.target == 0, 1, 0)
    cols_b_all = [c.replace(" ", "_") for c in raw_bc.feature_names]
    X_b = pd.DataFrame(raw_bc.data, columns=cols_b_all)[bc_cols]
    X_b_train, _, y_b_train, _ = train_test_split(X_b, y_b, test_size=0.2, random_state=42, stratify=y_b)
    scaler_b = bc_pipe.named_steps["scaler"]
    clf_b = bc_pipe.named_steps["classifier"]
    pos_b = list(clf_b.classes_).index(1)
    X_b_train_scaled = np.asarray(scaler_b.transform(X_b_train), dtype=float)

    np.random.seed(42)
    bg_kmeans = shap.kmeans(X_b_train_scaled, 40)
    exp_b = shap.KernelExplainer(lambda arr: clf_b.predict_proba(arr)[:, pos_b], bg_kmeans)
    _, X_b_sub, _, _ = train_test_split(X_b_train_scaled, y_b_train, test_size=60, random_state=42, stratify=y_b_train)
    np.random.seed(42)
    sv_b = np.asarray(exp_b.shap_values(X_b_sub, nsamples=160, silent=True), dtype=float)
    bc_global = build_bc_global_summary_dict(
        bc_cols,
        X_b_sub,
        sv_b,
        model_name=bc_info.get("model_name", "Support Vector Machine (RBF Balanced)"),
    )

    reference = {
        "schema_version": "1.0",
        "heart": {
            "background_data": heart_bg_data,
            "background_weights": heart_bg_weights,
            "global_summary": heart_global,
        },
        "diabetes": {
            "global_summary": diab_global,
        },
        "breast_cancer": {
            "background_data": np.asarray(bg_kmeans.data, dtype=float),
            "background_weights": np.asarray(bg_kmeans.weights, dtype=float),
            "global_summary": bc_global,
        },
    }

    out_path = os.path.join(mdir, SHAP_REFERENCE_FILENAME)
    joblib.dump(reference, out_path)
    print(f"Saved SHAP reference artifact to {out_path} ({os.path.getsize(out_path)} bytes)")
    return out_path


if __name__ == "__main__":
    build_shap_reference()
