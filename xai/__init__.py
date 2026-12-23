"""
Unified Explainable AI (SHAP) service facade for Multi-Disease Clinical AI System.
"""

from clinical_assistant import normalize_disease_type
from xai.breast_cancer_explanation import (
    explain_breast_cancer_prediction,
    get_breast_cancer_global_shap_summary,
    reset_breast_cancer_explainer_cache,
)
from xai.diabetes_explanation import (
    explain_diabetes_prediction,
    get_diabetes_global_shap_summary,
    reset_diabetes_explainer_cache,
)
from xai.heart_explanation import (
    explain_heart_prediction,
    get_heart_global_shap_summary,
    reset_heart_explainer_cache,
)
from xai.shap_explainer import (
    XAI_CLINICAL_DISCLAIMER,
    XAIError,
    XAIModelUnavailableError,
    XAIValidationError,
    clear_xai_cache,
    get_xai_cache_stats,
    render_global_summary_png,
    render_waterfall_png,
)


def explain_patient_prediction(
    disease_type,
    patient_data,
    *,
    patient_id=None,
    patient_name=None,
    stored_probability=None,
    predicted_label=None,
    risk_level=None,
    use_cache=True,
    **kwargs,
):
    """Route an individual patient prediction or historical record to its SHAP explainer."""
    norm = normalize_disease_type(disease_type)
    if norm == "heart":
        return explain_heart_prediction(
            patient_data,
            patient_id=patient_id,
            patient_name=patient_name,
            stored_probability=stored_probability,
            predicted_label=predicted_label,
            risk_level=risk_level,
            use_cache=use_cache,
            **kwargs,
        )
    if norm == "diabetes":
        return explain_diabetes_prediction(
            patient_data,
            patient_id=patient_id,
            patient_name=patient_name,
            stored_probability=stored_probability,
            predicted_label=predicted_label,
            risk_level=risk_level,
            use_cache=use_cache,
            **kwargs,
        )
    if norm == "breast_cancer":
        return explain_breast_cancer_prediction(
            patient_data,
            patient_id=patient_id,
            patient_name=patient_name,
            stored_probability=stored_probability,
            predicted_label=predicted_label,
            risk_level=risk_level,
            use_cache=use_cache,
            **kwargs,
        )
    raise XAIValidationError(f"Unsupported disease module for SHAP explanation: {disease_type!r}")


def explain_patient_record(disease_type, patient_row, use_cache=True):
    """Generate or fetch a cached SHAP explanation directly from a persisted DB row dict."""
    if not isinstance(patient_row, dict) or not patient_row.get("patient_id"):
        raise XAIValidationError("Valid authoritative patient record with patient_id is required.")

    return explain_patient_prediction(
        disease_type,
        patient_row,
        patient_id=patient_row.get("patient_id"),
        patient_name=patient_row.get("patient_name"),
        stored_probability=patient_row.get("probability"),
        predicted_label=patient_row.get("result"),
        risk_level=patient_row.get("risk_level"),
        use_cache=use_cache,
    )


def get_global_shap_summary(disease_type, **kwargs):
    """Return global training-cohort SHAP feature importance summary for a disease module."""
    norm = normalize_disease_type(disease_type)
    if norm == "heart":
        return get_heart_global_shap_summary(**kwargs)
    if norm == "diabetes":
        return get_diabetes_global_shap_summary(**kwargs)
    if norm == "breast_cancer":
        return get_breast_cancer_global_shap_summary(**kwargs)
    raise XAIValidationError(f"Unsupported disease module for global SHAP summary: {disease_type!r}")


def reset_all_xai_state():
    """Reset both explanation result cache and in-memory explainer singletons."""
    clear_xai_cache()
    reset_heart_explainer_cache()
    reset_diabetes_explainer_cache()
    reset_breast_cancer_explainer_cache()


__all__ = [
    "XAI_CLINICAL_DISCLAIMER",
    "XAIError",
    "XAIModelUnavailableError",
    "XAIValidationError",
    "clear_xai_cache",
    "explain_breast_cancer_prediction",
    "explain_diabetes_prediction",
    "explain_heart_prediction",
    "explain_patient_prediction",
    "explain_patient_record",
    "get_global_shap_summary",
    "get_xai_cache_stats",
    "render_global_summary_png",
    "render_waterfall_png",
    "reset_all_xai_state",
]
