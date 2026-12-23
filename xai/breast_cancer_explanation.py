"""
Breast Cancer (WDBC) SHAP Explainer (StandardScaler + RBF Support Vector Machine).
Uses shap.KernelExplainer with a training-only k-means background distribution in scaled space.
"""

import os
import threading
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from risk_config import classify_risk
from xai.shap_explainer import (
    DEFAULT_MODELS_DIR,
    SHAP_REFERENCE_FILENAME,
    XAIError,
    XAIModelUnavailableError,
    XAIValidationError,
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


_STATE_LOCK = threading.RLock()
_KERNEL_EXEC_LOCK = threading.Lock()
_CACHED_BUNDLE = None


def _wdbc_display_name(col_name):
    return str(col_name).replace("_", " ").title()


def _wdbc_unit(col_name):
    if col_name.endswith("_area") or col_name == "area_error":
        return "µm²"
    if any(k in col_name for k in ("radius", "perimeter")):
        return "µm"
    return ""


def _get_artifact_paths(models_dir=None):
    mdir = models_dir or DEFAULT_MODELS_DIR
    return {
        "pipeline": os.path.join(mdir, "breast_cancer_pipeline.pkl"),
        "columns": os.path.join(mdir, "breast_cancer_feature_columns.pkl"),
        "info": os.path.join(mdir, "breast_cancer_model_info.pkl"),
        "reference": os.path.join(mdir, SHAP_REFERENCE_FILENAME),
    }


def _load_bc_background(scaler, feature_columns, ref_path):
    """Build or load training-only scaled k-means background summary (never patient rows)."""
    if os.path.exists(ref_path):
        try:
            ref = joblib.load(ref_path)
            bc_ref = ref.get("breast_cancer", {}) if isinstance(ref, dict) else {}
            bg_data = bc_ref.get("background_data")
            bg_weights = bc_ref.get("background_weights")
            if bg_data is not None and bg_weights is not None:
                arr = np.asarray(bg_data, dtype=float)
                wts = np.asarray(bg_weights, dtype=float)
                if arr.ndim == 2 and arr.shape[1] == len(feature_columns) and len(wts) == arr.shape[0]:
                    return shap.utils._legacy.DenseData(arr, list(feature_columns), weights=wts)
        except Exception:
            pass

    raw = load_breast_cancer()
    y = np.where(raw.target == 0, 1, 0)
    cols = [c.replace(" ", "_") for c in raw.feature_names]
    X = pd.DataFrame(raw.data, columns=cols)[list(feature_columns)]
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled = np.asarray(scaler.transform(X_train), dtype=float)

    with _KERNEL_EXEC_LOCK:
        rng_state = np.random.get_state()
        try:
            np.random.seed(42)
            return shap.kmeans(X_train_scaled, 40)
        finally:
            np.random.set_state(rng_state)


def _get_bc_bundle(models_dir=None):
    global _CACHED_BUNDLE
    paths = _get_artifact_paths(models_dir=models_dir)
    version = compute_model_version([paths["pipeline"], paths["columns"]])

    with _STATE_LOCK:
        if (
            _CACHED_BUNDLE is not None
            and _CACHED_BUNDLE["version"] == version
            and _CACHED_BUNDLE["models_dir"] == os.path.abspath(models_dir or DEFAULT_MODELS_DIR)
        ):
            return _CACHED_BUNDLE

        for key in ("pipeline", "columns"):
            if not os.path.exists(paths[key]):
                raise XAIModelUnavailableError(
                    f"Required Breast Cancer model artifact missing: {os.path.basename(paths[key])}"
                )

        try:
            pipeline = joblib.load(paths["pipeline"])
            feature_columns = list(joblib.load(paths["columns"]))
        except Exception as exc:
            raise XAIModelUnavailableError(
                f"Unable to load Breast Cancer pipeline artifacts: {exc}"
            ) from exc

        try:
            model_info = joblib.load(paths["info"]) if os.path.exists(paths["info"]) else {}
        except Exception:
            model_info = {}

        if not hasattr(pipeline, "named_steps") or "scaler" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
            raise XAIModelUnavailableError("Breast Cancer pipeline missing expected scaler/classifier steps.")

        scaler = pipeline.named_steps["scaler"]
        classifier = pipeline.named_steps["classifier"]
        pos_idx = resolve_positive_class_index(getattr(classifier, "classes_", None), positive_label=1)
        background = _load_bc_background(scaler, feature_columns, paths["reference"])

        def _predict_positive_proba(scaled_matrix):
            arr = np.asarray(scaled_matrix, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return classifier.predict_proba(arr)[:, pos_idx]

        explainer = shap.KernelExplainer(_predict_positive_proba, background)

        bundle = {
            "version": version,
            "models_dir": os.path.abspath(models_dir or DEFAULT_MODELS_DIR),
            "pipeline": pipeline,
            "scaler": scaler,
            "classifier": classifier,
            "feature_columns": feature_columns,
            "model_info": model_info if isinstance(model_info, dict) else {},
            "pos_idx": pos_idx,
            "explainer": explainer,
            "paths": paths,
        }
        _CACHED_BUNDLE = bundle
        return bundle


def reset_breast_cancer_explainer_cache():
    """Clear in-memory cached Breast Cancer explainer bundle."""
    global _CACHED_BUNDLE
    with _STATE_LOCK:
        _CACHED_BUNDLE = None


def _extract_ordered_features(patient_data, feature_columns):
    """Extract ordered finite feature floats matching the 30 WDBC feature columns."""
    if not isinstance(patient_data, dict):
        raise XAIValidationError("Breast Cancer clinical record must be a dictionary.")

    values = {}
    for col in feature_columns:
        raw_val = patient_data.get(col)
        values[col] = parse_finite_float(raw_val, _wdbc_display_name(col))

    return pd.DataFrame([[values[col] for col in feature_columns]], columns=feature_columns), values


def explain_breast_cancer_prediction(
    patient_data,
    *,
    patient_id=None,
    patient_name=None,
    stored_probability=None,
    predicted_label=None,
    risk_level=None,
    models_dir=None,
    use_cache=True,
    nsamples=180,
):
    """Generate (or retrieve cached) local SHAP explanation for a Breast Cancer assessment."""
    bundle = _get_bc_bundle(models_dir=models_dir)
    feature_columns = bundle["feature_columns"]
    feature_df, numeric_map = _extract_ordered_features(patient_data, feature_columns)
    ordered_pairs = [(col, numeric_map[col]) for col in feature_columns]
    feat_fp = compute_feature_fingerprint(ordered_pairs)

    if use_cache and patient_id:
        cached = get_cached_explanation("breast_cancer", patient_id, bundle["version"], feat_fp)
        if cached is not None:
            return cached

    pos_idx = bundle["pos_idx"]
    pipeline = bundle["pipeline"]
    prob_malignant = float(pipeline.predict_proba(feature_df)[0][pos_idx])
    scaled = np.asarray(bundle["scaler"].transform(feature_df), dtype=float)

    with _KERNEL_EXEC_LOCK:
        rng_state = np.random.get_state()
        try:
            np.random.seed(42)
            raw_shap = bundle["explainer"].shap_values(
                scaled,
                nsamples=nsamples,
                silent=True,
            )
        finally:
            np.random.set_state(rng_state)

    sv, base_val = extract_positive_class_shap(
        raw_shap,
        bundle["explainer"].expected_value,
        pos_idx=0,  # KernelExplainer wraps 1D P(Malignant) directly
        expected_n_features=len(feature_columns),
    )

    reconstructed_prob = base_val + float(sv.sum())
    if abs(reconstructed_prob - prob_malignant) > 2e-2:
        raise XAIError(
            f"Breast Cancer SHAP consistency deviation exceeded tolerance: {reconstructed_prob:.4f} vs {prob_malignant:.4f}."
        )

    model_prob_pct = round(prob_malignant * 100.0, 2)
    final_prob_pct = float(stored_probability) if stored_probability is not None else model_prob_pct
    final_label = predicted_label or ("Malignant" if prob_malignant >= 0.5 else "Benign")
    final_risk = risk_level or classify_risk(final_prob_pct)

    feature_items = []
    for idx, col in enumerate(feature_columns):
        val = numeric_map[col]
        unit = _wdbc_unit(col)
        num_text = format_numeric_value(val, decimals=4 if abs(val) < 1.0 else 2)
        formatted = f"{num_text} {unit}".strip() if unit else num_text
        feature_items.append(
            {
                "name": col,
                "display_name": _wdbc_display_name(col),
                "raw_value": val,
                "formatted_value": formatted,
                "unit": unit,
                "shap_value": float(sv[idx]),
            }
        )

    payload = build_explanation_payload(
        disease_type="breast_cancer",
        disease_label="Breast Cytology (WDBC)",
        patient_id=patient_id,
        patient_name=patient_name or patient_data.get("patient_name", ""),
        explainer_name="SHAP KernelExplainer (RBF SVM)",
        model_name=bundle["model_info"].get("model_name", "Support Vector Machine (RBF Balanced)"),
        model_version=bundle["version"],
        feature_fingerprint=feat_fp,
        positive_class_label="Malignant Profile",
        output_unit="probability",
        base_value=base_val,
        model_output=prob_malignant,
        predicted_probability_pct=final_prob_pct,
        predicted_label=final_label,
        risk_level=final_risk,
        feature_items=feature_items,
        preprocessing_note="Explains the non-linear RBF SVM probability estimator through its fitted StandardScaler feature space using a training-cohort k-means background summary (K=40).",
        top_k=5,
        waterfall_k=10,
    )

    if use_cache and patient_id:
        store_cached_explanation("breast_cancer", patient_id, bundle["version"], feat_fp, payload)
    return payload


def get_breast_cancer_global_shap_summary(models_dir=None):
    """Compute or load global training-cohort SHAP importance summary for Breast Cancer."""
    bundle = _get_bc_bundle(models_dir=models_dir)
    ref_path = bundle["paths"]["reference"]

    if os.path.exists(ref_path):
        try:
            ref = joblib.load(ref_path)
            bc_ref = ref.get("breast_cancer", {}) if isinstance(ref, dict) else {}
            if bc_ref.get("global_summary"):
                return bc_ref["global_summary"]
        except Exception:
            pass

    feature_columns = bundle["feature_columns"]
    raw = load_breast_cancer()
    y = np.where(raw.target == 0, 1, 0)
    cols = [c.replace(" ", "_") for c in raw.feature_names]
    X = pd.DataFrame(raw.data, columns=cols)[feature_columns]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # Stratified 60-sample slice strictly from training split for interactive global summary fallback
    _, X_sub, _, _ = train_test_split(X_train, y_train, test_size=60, random_state=42, stratify=y_train)
    scaled_sub = np.asarray(bundle["scaler"].transform(X_sub), dtype=float)

    with _KERNEL_EXEC_LOCK:
        rng_state = np.random.get_state()
        try:
            np.random.seed(42)
            sv_mat = np.asarray(
                bundle["explainer"].shap_values(scaled_sub, nsamples=140, silent=True),
                dtype=float,
            )
        finally:
            np.random.set_state(rng_state)

    return build_bc_global_summary_dict(
        feature_columns=feature_columns,
        scaled_matrix=scaled_sub,
        shap_matrix=sv_mat,
        model_name=bundle["model_info"].get("model_name", "Support Vector Machine (RBF Balanced)"),
    )


def build_bc_global_summary_dict(
    feature_columns,
    scaled_matrix,
    shap_matrix,
    model_name="Support Vector Machine (RBF Balanced)",
):
    """Build serializable global Breast Cancer SHAP importance + sampled beeswarm points."""
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    features = [
        {
            "name": col,
            "display_name": _wdbc_display_name(col),
            "mean_abs_shap": round(float(mean_abs[idx]), 6),
        }
        for idx, col in enumerate(feature_columns)
    ]
    features.sort(key=lambda r: -r["mean_abs_shap"])

    top_names = {f["name"] for f in features[:12]}
    sample_n = min(len(shap_matrix), 80)
    beeswarm = []
    mins = np.min(scaled_matrix[:sample_n], axis=0)
    spans = np.maximum(np.max(scaled_matrix[:sample_n], axis=0) - mins, 1e-9)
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
        "disease_type": "breast_cancer",
        "disease_label": "Breast Cytology (WDBC)",
        "model_name": model_name,
        "explainer_name": "SHAP KernelExplainer",
        "output_unit_label": "Probability Contribution",
        "sample_count": int(len(shap_matrix)),
        "features": features,
        "beeswarm": beeswarm,
    }
