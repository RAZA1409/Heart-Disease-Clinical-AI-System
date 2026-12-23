"""
Diabetes Mellitus SHAP Explainer (ColumnTransformer + Balanced RandomForestClassifier).
Explains predictions through the fitted preprocessing pipeline (zero-value median imputation
for Glucose, BloodPressure, SkinThickness, Insulin, BMI + StandardScaler) using TreeExplainer.
"""

import os
import threading
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from risk_config import classify_risk
from xai.shap_explainer import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODELS_DIR,
    PROJECT_ROOT,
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


# Tuple: (model_feature_name, db_column_name, display_name, unit, zero_as_missing)
DIABETES_FEATURE_SPECS = (
    ("Pregnancies", "pregnancies", "Pregnancies", "count", False),
    ("Glucose", "glucose", "Plasma Glucose (2-hr)", "mg/dL", True),
    ("BloodPressure", "blood_pressure", "Diastolic Blood Pressure", "mmHg", True),
    ("SkinThickness", "skin_thickness", "Triceps Skin Thickness", "mm", True),
    ("Insulin", "insulin", "2-Hour Serum Insulin", "µU/mL", True),
    ("BMI", "bmi", "Body Mass Index (BMI)", "kg/m²", True),
    ("DiabetesPedigreeFunction", "dpf", "Diabetes Pedigree Function", "", False),
    ("Age", "age", "Age", "yrs", False),
)

_SPEC_BY_MODEL_COL = {spec[0]: spec for spec in DIABETES_FEATURE_SPECS}
_STATE_LOCK = threading.RLock()
_CACHED_BUNDLE = None


def _get_artifact_paths(models_dir=None, dataset_path=None):
    mdir = models_dir or DEFAULT_MODELS_DIR
    default_data = os.path.join(DEFAULT_DATA_DIR, "diabetes.csv")
    if not os.path.exists(default_data):
        default_data = os.path.join(PROJECT_ROOT, "diabetes.csv")
    dpath = dataset_path or default_data
    return {
        "pipeline": os.path.join(mdir, "diabetes_pipeline.pkl"),
        "columns": os.path.join(mdir, "diabetes_feature_columns.pkl"),
        "info": os.path.join(mdir, "diabetes_model_info.pkl"),
        "reference": os.path.join(mdir, SHAP_REFERENCE_FILENAME),
        "dataset": dpath,
    }


def _resolve_transformed_metadata(preprocessor, raw_feature_columns):
    """Extract ColumnTransformer output column order and fitted SimpleImputer medians."""
    transformed_cols = []
    for _, _, cols in preprocessor.transformers_:
        if isinstance(cols, (list, tuple)):
            transformed_cols.extend(list(cols))
    if not transformed_cols:
        transformed_cols = list(raw_feature_columns)

    imputed_medians = {}
    try:
        impute_pipe = preprocessor.named_transformers_.get("impute_and_scale")
        if impute_pipe is not None and "imputer" in impute_pipe.named_steps:
            imp = impute_pipe.named_steps["imputer"]
            zero_cols = next(
                (list(cols) for name, _, cols in preprocessor.transformers_ if name == "impute_and_scale"),
                [],
            )
            if hasattr(imp, "statistics_") and len(imp.statistics_) == len(zero_cols):
                imputed_medians = {
                    str(col): float(val) for col, val in zip(zero_cols, imp.statistics_)
                }
    except Exception:
        imputed_medians = {}

    return transformed_cols, imputed_medians


def _get_diabetes_bundle(models_dir=None, dataset_path=None):
    global _CACHED_BUNDLE
    paths = _get_artifact_paths(models_dir=models_dir, dataset_path=dataset_path)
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
                    f"Required Diabetes model artifact missing: {os.path.basename(paths[key])}"
                )

        try:
            pipeline = joblib.load(paths["pipeline"])
            feature_columns = list(joblib.load(paths["columns"]))
        except Exception as exc:
            raise XAIModelUnavailableError(
                f"Unable to load Diabetes pipeline artifacts: {exc}"
            ) from exc

        try:
            model_info = joblib.load(paths["info"]) if os.path.exists(paths["info"]) else {}
        except Exception:
            model_info = {}

        if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
            raise XAIModelUnavailableError("Diabetes pipeline missing expected preprocessor/classifier steps.")

        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        transformed_cols, imputed_medians = _resolve_transformed_metadata(preprocessor, feature_columns)

        if len(transformed_cols) != int(getattr(classifier, "n_features_in_", len(transformed_cols))):
            raise XAIModelUnavailableError(
                "Transformed Diabetes feature dimension does not match RandomForestClassifier."
            )

        pos_idx = resolve_positive_class_index(getattr(classifier, "classes_", None), positive_label=1)
        explainer = shap.TreeExplainer(classifier)

        bundle = {
            "version": version,
            "models_dir": os.path.abspath(models_dir or DEFAULT_MODELS_DIR),
            "pipeline": pipeline,
            "preprocessor": preprocessor,
            "classifier": classifier,
            "feature_columns": feature_columns,
            "transformed_columns": transformed_cols,
            "imputed_medians": imputed_medians,
            "model_info": model_info if isinstance(model_info, dict) else {},
            "pos_idx": pos_idx,
            "explainer": explainer,
            "paths": paths,
        }
        _CACHED_BUNDLE = bundle
        return bundle


def reset_diabetes_explainer_cache():
    """Clear in-memory cached Diabetes explainer bundle."""
    global _CACHED_BUNDLE
    with _STATE_LOCK:
        _CACHED_BUNDLE = None


def _extract_ordered_features(patient_data, feature_columns):
    """Extract ordered finite feature floats matching diabetes_feature_columns."""
    if not isinstance(patient_data, dict):
        raise XAIValidationError("Diabetes clinical record must be a dictionary.")

    values = {}
    for col in feature_columns:
        spec = _SPEC_BY_MODEL_COL.get(col)
        if spec is None:
            raise XAIModelUnavailableError(f"Unmapped Diabetes feature: {col}")
        _, db_col, display_name, _, _ = spec
        if col in patient_data and patient_data[col] is not None:
            raw_val = patient_data[col]
        elif db_col in patient_data:
            raw_val = patient_data[db_col]
        else:
            raw_val = None
        values[col] = parse_finite_float(raw_val, display_name)

    return pd.DataFrame([[values[col] for col in feature_columns]], columns=feature_columns), values


def explain_diabetes_prediction(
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
    """Generate (or retrieve cached) local SHAP explanation through the Diabetes pipeline."""
    bundle = _get_diabetes_bundle(models_dir=models_dir, dataset_path=dataset_path)
    feature_columns = bundle["feature_columns"]
    transformed_columns = bundle["transformed_columns"]
    feature_df, numeric_map = _extract_ordered_features(patient_data, feature_columns)
    ordered_pairs = [(col, numeric_map[col]) for col in feature_columns]
    feat_fp = compute_feature_fingerprint(ordered_pairs)

    if use_cache and patient_id:
        cached = get_cached_explanation("diabetes", patient_id, bundle["version"], feat_fp)
        if cached is not None:
            return cached

    pos_idx = bundle["pos_idx"]
    pipeline = bundle["pipeline"]
    prob_pos = float(pipeline.predict_proba(feature_df)[0][pos_idx])

    transformed_x = np.asarray(bundle["preprocessor"].transform(feature_df), dtype=float)
    raw_shap = bundle["explainer"].shap_values(transformed_x)
    sv, base_val = extract_positive_class_shap(
        raw_shap,
        bundle["explainer"].expected_value,
        pos_idx,
        len(transformed_columns),
    )

    reconstructed_prob = base_val + float(sv.sum())
    if abs(reconstructed_prob - prob_pos) > 1e-3:
        raise XAIError(
            f"Diabetes SHAP probability consistency check failed: {reconstructed_prob:.6f} vs {prob_pos:.6f}."
        )

    model_prob_pct = round(prob_pos * 100.0, 2)
    final_prob_pct = float(stored_probability) if stored_probability is not None else model_prob_pct
    final_label = predicted_label or ("Present" if prob_pos >= 0.5 else "Absent")
    final_risk = risk_level or classify_risk(final_prob_pct)

    imputed_medians = bundle["imputed_medians"]
    imputed_cols_used = []
    feature_items = []
    for idx, tcol in enumerate(transformed_columns):
        _, _, display_name, unit, zero_as_missing = _SPEC_BY_MODEL_COL[tcol]
        raw_val = numeric_map[tcol]
        decimals = 3 if tcol == "DiabetesPedigreeFunction" else (1 if tcol in ("BMI", "Glucose", "BloodPressure", "SkinThickness", "Insulin") and not float(raw_val).is_integer() else None)
        num_text = format_numeric_value(raw_val, decimals=decimals)
        formatted = f"{num_text} {unit}".strip() if unit else num_text

        note = ""
        if zero_as_missing and abs(raw_val) < 1e-9:
            imputed_cols_used.append(display_name)
            median_val = imputed_medians.get(tcol)
            if median_val is not None:
                note = f"Zero recorded -> pipeline median-imputed ({median_val:.1f} {unit})".strip()
            else:
                note = "Zero recorded -> median-imputed by pipeline"

        feature_items.append(
            {
                "name": tcol,
                "display_name": display_name,
                "raw_value": raw_val,
                "formatted_value": formatted,
                "value_note": note,
                "unit": unit,
                "shap_value": float(sv[idx]),
            }
        )

    prep_note = (
        "Evaluated through the exact ColumnTransformer preprocessing pipeline (zero-as-missing median "
        "imputation + StandardScaler) and tree-path-dependent Random Forest TreeExplainer."
    )
    if imputed_cols_used:
        prep_note += f" Zero inputs imputed using training medians for: {', '.join(imputed_cols_used)}."

    payload = build_explanation_payload(
        disease_type="diabetes",
        disease_label="Diabetes Mellitus",
        patient_id=patient_id,
        patient_name=patient_name or patient_data.get("patient_name", ""),
        explainer_name="SHAP TreeExplainer (Pipeline-Aligned)",
        model_name=bundle["model_info"].get("model_name", "Random Forest Classifier (Balanced)"),
        model_version=bundle["version"],
        feature_fingerprint=feat_fp,
        positive_class_label="Diabetes Present",
        output_unit="probability",
        base_value=base_val,
        model_output=prob_pos,
        predicted_probability_pct=final_prob_pct,
        predicted_label=final_label,
        risk_level=final_risk,
        feature_items=feature_items,
        preprocessing_note=prep_note,
        top_k=5,
        waterfall_k=8,
    )

    if use_cache and patient_id:
        store_cached_explanation("diabetes", patient_id, bundle["version"], feat_fp, payload)
    return payload


def get_diabetes_global_shap_summary(models_dir=None, dataset_path=None):
    """Compute or load global training-cohort SHAP importance summary for Diabetes."""
    bundle = _get_diabetes_bundle(models_dir=models_dir, dataset_path=dataset_path)
    ref_path = bundle["paths"]["reference"]

    if os.path.exists(ref_path):
        try:
            ref = joblib.load(ref_path)
            diab_ref = ref.get("diabetes", {}) if isinstance(ref, dict) else {}
            if diab_ref.get("global_summary"):
                return diab_ref["global_summary"]
        except Exception:
            pass

    dpath = bundle["paths"]["dataset"]
    if not os.path.exists(dpath):
        raise XAIModelUnavailableError("Diabetes training dataset and SHAP reference summary are unavailable.")

    df = pd.read_csv(dpath)
    feature_columns = bundle["feature_columns"]
    X = df[feature_columns]
    y = df["Outcome"]
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    transformed_train = np.asarray(bundle["preprocessor"].transform(X_train), dtype=float)

    raw_sv = bundle["explainer"].shap_values(transformed_train)
    if isinstance(raw_sv, list):
        sv_mat = np.asarray(raw_sv[bundle["pos_idx"]], dtype=float)
    else:
        arr = np.asarray(raw_sv, dtype=float)
        sv_mat = arr[:, :, bundle["pos_idx"]] if arr.ndim == 3 else arr

    return build_diabetes_global_summary_dict(
        transformed_columns=bundle["transformed_columns"],
        transformed_matrix=transformed_train,
        shap_matrix=sv_mat,
        model_name=bundle["model_info"].get("model_name", "Random Forest Classifier (Balanced)"),
    )


def build_diabetes_global_summary_dict(
    transformed_columns,
    transformed_matrix,
    shap_matrix,
    model_name="Random Forest Classifier (Balanced)",
):
    """Build serializable global Diabetes SHAP importance + sampled beeswarm points."""
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    features = []
    for idx, tcol in enumerate(transformed_columns):
        _, _, display_name, _, _ = _SPEC_BY_MODEL_COL[tcol]
        features.append(
            {
                "name": tcol,
                "display_name": display_name,
                "mean_abs_shap": round(float(mean_abs[idx]), 6),
            }
        )
    features.sort(key=lambda r: -r["mean_abs_shap"])

    sample_n = min(len(shap_matrix), 150)
    beeswarm = []
    mins = np.min(transformed_matrix[:sample_n], axis=0)
    spans = np.maximum(np.max(transformed_matrix[:sample_n], axis=0) - mins, 1e-9)
    for col_idx, tcol in enumerate(transformed_columns):
        for row_idx in range(sample_n):
            norm_val = float((transformed_matrix[row_idx, col_idx] - mins[col_idx]) / spans[col_idx])
            beeswarm.append(
                {
                    "name": tcol,
                    "shap_value": round(float(shap_matrix[row_idx, col_idx]), 5),
                    "norm_value": round(norm_val, 3),
                }
            )

    return {
        "disease_type": "diabetes",
        "disease_label": "Diabetes Mellitus",
        "model_name": model_name,
        "explainer_name": "SHAP TreeExplainer",
        "output_unit_label": "Probability Contribution",
        "sample_count": int(len(shap_matrix)),
        "features": features,
        "beeswarm": beeswarm,
    }
