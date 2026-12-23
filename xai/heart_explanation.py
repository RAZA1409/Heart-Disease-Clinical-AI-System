"""
Heart Disease SHAP Explainer (Logistic Regression + StandardScaler).
Uses shap.LinearExplainer on StandardScaler-transformed clinical features.
"""

import os
import threading
import joblib
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from risk_config import classify_risk
from xai.shap_explainer import (
    DEFAULT_MODELS_DIR,
    PROJECT_ROOT,
    SHAP_REFERENCE_FILENAME,
    XAIError,
    XAIModelUnavailableError,
    build_explanation_payload,
    compute_feature_fingerprint,
    compute_model_version,
    extract_positive_class_shap,
    format_numeric_value,
    get_cached_explanation,
    parse_finite_float,
    resolve_positive_class_index,
    store_cached_explanation,
)


HEART_REVERSE_LABELS = {
    "Sex": {1: "Male", 0: "Female"},
    "Chest pain type": {
        1: "Typical Angina",
        2: "Atypical Angina",
        3: "Non-Anginal Pain",
        4: "Asymptomatic",
    },
    "FBS over 120": {1: "Yes (>120 mg/dL)", 0: "No (<=120 mg/dL)"},
    "EKG results": {
        0: "Normal",
        1: "ST-T Abnormality",
        2: "Left Ventricular Hypertrophy",
    },
    "Exercise angina": {1: "Yes", 0: "No"},
    "Slope of ST": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "Thallium": {3: "Normal", 6: "Fixed Defect", 7: "Reversible Defect"},
}

# Tuple: (model_feature_name, db_column_name, display_name, unit)
HEART_FEATURE_SPECS = (
    ("Age", "age", "Age", "yrs"),
    ("Sex", "sex", "Biological Sex", ""),
    ("Chest pain type", "cp", "Chest Pain Type", ""),
    ("BP", "trestbps", "Resting Blood Pressure", "mmHg"),
    ("Cholesterol", "chol", "Serum Cholesterol", "mg/dL"),
    ("FBS over 120", "fbs", "Fasting Blood Sugar > 120", ""),
    ("EKG results", "restecg", "Resting ECG Results", ""),
    ("Max HR", "thalach", "Maximum Heart Rate", "bpm"),
    ("Exercise angina", "exang", "Exercise-Induced Angina", ""),
    ("ST depression", "oldpeak", "ST Depression (Oldpeak)", "mm"),
    ("Slope of ST", "slope", "ST Segment Slope", ""),
    ("Number of vessels fluro", "ca", "Major Vessels (Fluoroscopy)", ""),
    ("Thallium", "thal", "Thallium Stress Test", ""),
)

_SPEC_BY_MODEL_COL = {spec[0]: spec for spec in HEART_FEATURE_SPECS}
_STATE_LOCK = threading.RLock()
_CACHED_BUNDLE = None


def _get_artifact_paths(models_dir=None, dataset_path=None):
    mdir = models_dir or DEFAULT_MODELS_DIR
    dpath = dataset_path or os.path.join(PROJECT_ROOT, "Heart_Disease_Cleaned.csv")
    return {
        "model": os.path.join(mdir, "best_model.pkl"),
        "scaler": os.path.join(mdir, "scaler.pkl"),
        "columns": os.path.join(mdir, "feature_columns.pkl"),
        "info": os.path.join(mdir, "model_info.pkl"),
        "reference": os.path.join(mdir, SHAP_REFERENCE_FILENAME),
        "dataset": dpath,
    }


def _load_heart_background(scaler, feature_columns, ref_path, dataset_path):
    """Load training-only k-means centroid background without touching patient records."""
    if os.path.exists(ref_path):
        try:
            ref = joblib.load(ref_path)
            heart_ref = ref.get("heart", {}) if isinstance(ref, dict) else {}
            bg_data = heart_ref.get("background_data")
            bg_weights = heart_ref.get("background_weights")
            if bg_data is not None:
                arr = np.asarray(bg_data, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == len(feature_columns) and arr.shape[0] >= 2:
                    if bg_weights is not None:
                        wts = np.asarray(bg_weights, dtype=float)
                        if wts.ndim == 1 and len(wts) == arr.shape[0] and np.all(wts > 0):
                            # Expand integer cluster counts (or normalized weights) in memory to
                            # preserve the exact weighted training expectation in Independent masker.
                            if np.all(np.abs(wts - np.round(wts)) < 1e-6) and np.sum(wts) >= len(arr):
                                counts = np.maximum(1, np.round(wts).astype(int))
                            else:
                                counts = np.maximum(1, np.round((wts / np.sum(wts)) * 200.0).astype(int))
                            return np.repeat(arr, counts, axis=0)
                    return arr
            # Backward compatibility if an older reference layout is loaded
            legacy_bg = heart_ref.get("background_scaled")
            if legacy_bg is not None:
                arr = np.asarray(legacy_bg, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == len(feature_columns) and arr.shape[0] >= 10:
                    return arr
        except Exception:
            pass

    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        X = df[list(feature_columns)].dropna()
        X_train, _, _, _ = train_test_split(X, df.loc[X.index, "Heart Disease"], test_size=0.2, random_state=42)
        X_train_scaled = np.asarray(scaler.transform(X_train), dtype=float)
        n_centroids = min(40, len(X_train_scaled))
        if n_centroids >= 2:
            km = KMeans(n_clusters=n_centroids, random_state=42, n_init=10).fit(X_train_scaled)
            counts = np.bincount(km.labels_, minlength=n_centroids).astype(int)
            return np.repeat(np.asarray(km.cluster_centers_, dtype=float), counts, axis=0)
        return X_train_scaled

    # Analytical zero-mean unit-std fallback in standardized StandardScaler space
    return np.zeros((1, len(feature_columns)), dtype=float)


def _get_heart_bundle(models_dir=None, dataset_path=None):
    global _CACHED_BUNDLE
    paths = _get_artifact_paths(models_dir=models_dir, dataset_path=dataset_path)
    version = compute_model_version([paths["model"], paths["scaler"], paths["columns"]])

    with _STATE_LOCK:
        if (
            _CACHED_BUNDLE is not None
            and _CACHED_BUNDLE["version"] == version
            and _CACHED_BUNDLE["models_dir"] == os.path.abspath(models_dir or DEFAULT_MODELS_DIR)
        ):
            return _CACHED_BUNDLE

        for key in ("model", "scaler", "columns"):
            if not os.path.exists(paths[key]):
                raise XAIModelUnavailableError(
                    f"Required Heart Disease model artifact missing: {os.path.basename(paths[key])}"
                )

        try:
            model = joblib.load(paths["model"])
            scaler = joblib.load(paths["scaler"])
            feature_columns = list(joblib.load(paths["columns"]))
        except Exception as exc:
            raise XAIModelUnavailableError(
                f"Unable to load Heart Disease model artifacts: {exc}"
            ) from exc

        try:
            model_info = joblib.load(paths["info"]) if os.path.exists(paths["info"]) else {}
        except Exception:
            model_info = {}

        if len(feature_columns) != len(HEART_FEATURE_SPECS):
            raise XAIModelUnavailableError(
                f"Unexpected Heart Disease feature count: {len(feature_columns)}"
            )

        pos_idx = resolve_positive_class_index(getattr(model, "classes_", None), positive_label=1)
        background = _load_heart_background(
            scaler, feature_columns, paths["reference"], paths["dataset"]
        )
        masker = shap.maskers.Independent(background, max_samples=max(1, len(background)))
        explainer = shap.LinearExplainer(model, masker)

        bundle = {
            "version": version,
            "models_dir": os.path.abspath(models_dir or DEFAULT_MODELS_DIR),
            "model": model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "model_info": model_info if isinstance(model_info, dict) else {},
            "pos_idx": pos_idx,
            "explainer": explainer,
            "background": background,
            "paths": paths,
        }
        _CACHED_BUNDLE = bundle
        return bundle


def reset_heart_explainer_cache():
    """Clear in-memory cached Heart Disease explainer bundle."""
    global _CACHED_BUNDLE
    with _STATE_LOCK:
        _CACHED_BUNDLE = None


def _extract_ordered_features(patient_data, feature_columns):
    """Extract ordered finite feature floats from either DB row keys or model DataFrame keys."""
    if not isinstance(patient_data, dict):
        raise XAIValidationError("Patient clinical record must be a dictionary.")

    values = {}
    for col in feature_columns:
        spec = _SPEC_BY_MODEL_COL.get(col)
        if spec is None:
            raise XAIModelUnavailableError(f"Unmapped Heart Disease model feature: {col}")
        _, db_col, display_name, _ = spec
        if col in patient_data and patient_data[col] is not None:
            raw_val = patient_data[col]
        elif db_col in patient_data:
            raw_val = patient_data[db_col]
        else:
            raw_val = None
        values[col] = parse_finite_float(raw_val, display_name)

    return pd.DataFrame([[values[col] for col in feature_columns]], columns=feature_columns), values


def _format_heart_value(model_col, val, unit):
    """Format recorded Heart Disease value cleanly with categorical decoding when applicable."""
    if model_col in HEART_REVERSE_LABELS:
        int_val = int(round(val))
        label = HEART_REVERSE_LABELS[model_col].get(int_val)
        if label is not None and abs(val - int_val) < 1e-6:
            return f"{label} ({int_val})"
    num_str = format_numeric_value(val, decimals=1 if model_col == "ST depression" and not float(val).is_integer() else None)
    return f"{num_str} {unit}".strip() if unit else num_str


def explain_heart_prediction(
    patient_data,
    *,
    patient_id=None,
    patient_name=None,
    stored_probability=None,
    predicted_label=None,
    risk_level=None,
    models_dir=None,
    dataset_path=None,
    use_cache=True,
):
    """Generate (or retrieve cached) local SHAP explanation for a Heart Disease patient."""
    bundle = _get_heart_bundle(models_dir=models_dir, dataset_path=dataset_path)
    feature_columns = bundle["feature_columns"]
    feature_df, numeric_map = _extract_ordered_features(patient_data, feature_columns)
    ordered_pairs = [(col, numeric_map[col]) for col in feature_columns]
    feat_fp = compute_feature_fingerprint(ordered_pairs)

    if use_cache and patient_id:
        cached = get_cached_explanation("heart", patient_id, bundle["version"], feat_fp)
        if cached is not None:
            return cached

    scaled = bundle["scaler"].transform(feature_df)
    pos_idx = bundle["pos_idx"]
    model = bundle["model"]
    prob_pos = float(model.predict_proba(scaled)[0][pos_idx])
    decision_logit = float(model.decision_function(scaled)[0])

    # Confirm decision_function sign matches class 1 relative to classes_[1]
    if pos_idx == 0:
        decision_logit = -decision_logit

    raw_shap = bundle["explainer"].shap_values(scaled)
    # Binary LinearExplainer on LogisticRegression yields (1, n_features) in logit space of classes_[1].
    if isinstance(raw_shap, list) or (isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3):
        sv, base_val = extract_positive_class_shap(
            raw_shap, bundle["explainer"].expected_value, pos_idx, len(feature_columns)
        )
    else:
        sv = np.asarray(raw_shap, dtype=float).reshape(-1)
        if sv.shape != (len(feature_columns),):
            raise XAIError(f"Heart SHAP shape mismatch: got {sv.shape}")
        ev = np.asarray(bundle["explainer"].expected_value, dtype=float).reshape(-1)
        base_val = float(ev[0])
        if pos_idx == 0:
            sv = -sv
            base_val = -base_val

    if not np.all(np.isfinite(sv)):
        raise XAIError("Heart Disease SHAP produced non-finite values.")

    reconstructed_prob = float(expit(base_val + float(sv.sum())))
    if abs(reconstructed_prob - prob_pos) > 1e-3:
        raise XAIError(
            f"Heart SHAP probability consistency check failed: reconstructed {reconstructed_prob:.5f} vs {prob_pos:.5f}."
        )

    model_prob_pct = round(prob_pos * 100.0, 2)
    final_prob_pct = float(stored_probability) if stored_probability is not None else model_prob_pct
    final_label = predicted_label or ("Present" if prob_pos >= 0.5 else "Absent")
    final_risk = risk_level or classify_risk(final_prob_pct)

    feature_items = []
    for idx, col in enumerate(feature_columns):
        _, _, display_name, unit = _SPEC_BY_MODEL_COL[col]
        val = numeric_map[col]
        feature_items.append(
            {
                "name": col,
                "display_name": display_name,
                "raw_value": val,
                "formatted_value": _format_heart_value(col, val, unit),
                "unit": unit,
                "shap_value": float(sv[idx]),
            }
        )

    payload = build_explanation_payload(
        disease_type="heart",
        disease_label="Cardiovascular Disease",
        patient_id=patient_id,
        patient_name=patient_name or patient_data.get("patient_name", ""),
        explainer_name="SHAP LinearExplainer (Log-Odds Exact)",
        model_name=bundle["model_info"].get("model_name", "Logistic Regression"),
        model_version=bundle["version"],
        feature_fingerprint=feat_fp,
        positive_class_label="Heart Disease Present",
        output_unit="log_odds",
        base_value=base_val,
        model_output=decision_logit,
        predicted_probability_pct=final_prob_pct,
        predicted_label=final_label,
        risk_level=final_risk,
        feature_items=feature_items,
        preprocessing_note="Evaluated in StandardScaler-normalized 13-feature space matching production inference; contributions sum additively to model log-odds and map monotonically to probability.",
        top_k=5,
        waterfall_k=10,
    )

    if use_cache and patient_id:
        store_cached_explanation("heart", patient_id, bundle["version"], feat_fp, payload)
    return payload


def get_heart_global_shap_summary(models_dir=None, dataset_path=None):
    """Compute or load global training-cohort SHAP importance summary for Heart Disease."""
    bundle = _get_heart_bundle(models_dir=models_dir, dataset_path=dataset_path)
    feature_columns = bundle["feature_columns"]
    ref_path = bundle["paths"]["reference"]

    if os.path.exists(ref_path):
        try:
            ref = joblib.load(ref_path)
            heart_ref = ref.get("heart", {}) if isinstance(ref, dict) else {}
            if heart_ref.get("global_summary"):
                return heart_ref["global_summary"]
        except Exception:
            pass

    bg = bundle["background"]
    if bg.shape[0] < 2:
        raise XAIModelUnavailableError("Insufficient training background data for global Heart SHAP summary.")

    raw_sv = bundle["explainer"].shap_values(bg)
    sv_mat = np.asarray(raw_sv, dtype=float)
    if sv_mat.ndim == 3:
        sv_mat = sv_mat[:, :, bundle["pos_idx"]]
    elif bundle["pos_idx"] == 0:
        sv_mat = -sv_mat

    return build_heart_global_summary_dict(
        feature_columns=feature_columns,
        scaled_matrix=bg,
        shap_matrix=sv_mat,
        model_name=bundle["model_info"].get("model_name", "Logistic Regression"),
    )


def build_heart_global_summary_dict(feature_columns, scaled_matrix, shap_matrix, model_name="Logistic Regression"):
    """Build serializable global Heart SHAP importance + sampled beeswarm points."""
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    features = []
    for idx, col in enumerate(feature_columns):
        _, _, display_name, _ = _SPEC_BY_MODEL_COL[col]
        features.append(
            {
                "name": col,
                "display_name": display_name,
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
            }
        )
    features.sort(key=lambda r: -r["mean_abs_shap"])

    # Normalize feature values to [0, 1] per column purely for cohort beeswarm coloring
    sample_n = min(len(shap_matrix), 120)
    beeswarm = []
    mins = np.min(scaled_matrix[:sample_n], axis=0)
    spans = np.maximum(np.max(scaled_matrix[:sample_n], axis=0) - mins, 1e-9)
    top_names = {f["name"] for f in features[:12]}
    for col_idx, col in enumerate(feature_columns):
        if col not in top_names:
            continue
        for row_idx in range(sample_n):
            norm_val = float((scaled_matrix[row_idx, col_idx] - mins[col_idx]) / spans[col_idx])
            beeswarm.append(
                {
                    "name": col,
                    "shap_value": round(float(shap_matrix[row_idx, col_idx]), 5),
                    "norm_value": round(norm_val, 3),
                }
            )

    return {
        "disease_type": "heart",
        "disease_label": "Cardiovascular Disease",
        "model_name": model_name,
        "explainer_name": "SHAP LinearExplainer",
        "output_unit_label": "Log-Odds",
        "sample_count": int(len(shap_matrix)),
        "features": features,
        "beeswarm": beeswarm,
    }
