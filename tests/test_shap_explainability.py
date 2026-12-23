import os
import sys
import math
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from werkzeug.security import generate_password_hash

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture(autouse=True)
def isolated_env_and_db(monkeypatch, tmp_path):
    """Isolate environment variables, SQLite database, and XAI cache for every test."""
    for key in ("DATABASE_URL", "TEST_POSTGRES_URL", "RENDER", "FLASK_ENV", "ADMIN_DEFAULT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    test_db = str(tmp_path / "shap_test.db")
    monkeypatch.setenv("DATABASE_PATH", test_db)

    from database import get_db_connection, init_db
    from xai import reset_all_xai_state

    reset_all_xai_state()
    init_db()
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM users")
        conn.execute(
            "INSERT INTO users (username, password) VALUES (?, ?)",
            ("admin", generate_password_hash("Admin@1234")),
        )
        conn.commit()
    finally:
        conn.close()
    yield test_db
    reset_all_xai_state()


def _sample_heart_record():
    return {
        "patient_id": "PID_SHAP_HEART_01",
        "patient_name": "Arthur Pendelton",
        "age": 63,
        "sex": 1,
        "cp": 4,
        "trestbps": 145,
        "chol": 286,
        "fbs": 0,
        "restecg": 2,
        "thalach": 108,
        "exang": 1,
        "oldpeak": 2.6,
        "slope": 2,
        "ca": 2,
        "thal": 7,
    }


def _sample_diabetes_record(zero_missing=True):
    return {
        "patient_id": "DPID_SHAP_DIAB_01",
        "patient_name": "Clara Oswald",
        "age": 50,
        "pregnancies": 6,
        "glucose": 168.0,
        "blood_pressure": 82.0,
        "skin_thickness": 0.0 if zero_missing else 34.0,
        "insulin": 0.0 if zero_missing else 185.0,
        "bmi": 34.8,
        "dpf": 0.72,
    }


def _sample_bc_record():
    raw = load_breast_cancer()
    cols = [c.replace(" ", "_") for c in raw.feature_names]
    record = {col: float(val) for col, val in zip(cols, raw.data[0])}
    record["patient_id"] = "BCP_SHAP_BC_01"
    record["patient_name"] = "Elena Rostova"
    record["age"] = 54
    return record


def _auth_client():
    from app import app

    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user"] = "admin"
        sess["csrf_token"] = "test_csrf_token"
    return client


def test_heart_shap_explainer_feature_mapping_and_logit_additivity():
    """Verify Heart LogisticRegression uses LinearExplainer with exact feature order and sigmoid match."""
    from app import feature_columns, model, scaler
    from xai import XAI_CLINICAL_DISCLAIMER, explain_heart_prediction

    rec = _sample_heart_record()
    exp = explain_heart_prediction(rec, patient_id=rec["patient_id"])

    assert exp["available"] is True
    assert "LinearExplainer" in exp["explainer_name"]
    assert exp["output_unit"] == "log_odds"
    assert exp["feature_count"] == len(feature_columns) == 13
    assert len(exp["top_features"]) == 5
    assert exp["clinical_disclaimer"] == XAI_CLINICAL_DISCLAIMER

    df = pd.DataFrame([{
        "Age": rec["age"],
        "Sex": rec["sex"],
        "Chest pain type": rec["cp"],
        "BP": rec["trestbps"],
        "Cholesterol": rec["chol"],
        "FBS over 120": rec["fbs"],
        "EKG results": rec["restecg"],
        "Max HR": rec["thalach"],
        "Exercise angina": rec["exang"],
        "ST depression": rec["oldpeak"],
        "Slope of ST": rec["slope"],
        "Number of vessels fluro": rec["ca"],
        "Thallium": rec["thal"],
    }])[feature_columns]
    pos_idx = list(model.classes_).index(1)
    expected_prob = float(model.predict_proba(scaler.transform(df))[0][pos_idx])

    shap_sum = sum(item["shap_value"] for item in exp["contributions"])
    reconstructed_prob = float(expit(exp["base_value"] + shap_sum))
    assert abs(reconstructed_prob - expected_prob) < 1e-4
    assert abs(exp["predicted_probability"] - round(expected_prob * 100.0, 2)) < 1e-6

    by_name = {c["name"]: c for c in exp["contributions"]}
    assert by_name["Chest pain type"]["formatted_value"] == "Asymptomatic (4)"
    assert by_name["Thallium"]["formatted_value"] == "Reversible Defect (7)"
    assert by_name["Number of vessels fluro"]["raw_value"] == 2.0


def test_diabetes_shap_uses_fitted_pipeline_and_preserves_zero_imputation_semantics():
    """Verify Diabetes TreeExplainer passes inputs through ColumnTransformer & aligns column order."""
    from app import diabetes_feature_columns, diabetes_pipeline
    from xai import explain_diabetes_prediction

    rec = _sample_diabetes_record(zero_missing=True)
    exp = explain_diabetes_prediction(rec, patient_id=rec["patient_id"])

    assert exp["available"] is True
    assert "TreeExplainer" in exp["explainer_name"]
    assert exp["output_unit"] == "probability"
    assert exp["feature_count"] == 8

    raw_df = pd.DataFrame([{
        "Pregnancies": rec["pregnancies"],
        "Glucose": rec["glucose"],
        "BloodPressure": rec["blood_pressure"],
        "SkinThickness": rec["skin_thickness"],
        "Insulin": rec["insulin"],
        "BMI": rec["bmi"],
        "DiabetesPedigreeFunction": rec["dpf"],
        "Age": rec["age"],
    }])[diabetes_feature_columns]
    pos_idx = list(diabetes_pipeline.classes_).index(1)
    expected_prob = float(diabetes_pipeline.predict_proba(raw_df)[0][pos_idx])

    reconstructed_prob = exp["base_value"] + sum(c["shap_value"] for c in exp["contributions"])
    assert abs(reconstructed_prob - expected_prob) < 1e-4
    assert exp["additivity_error"] < 1e-5

    # Patient table must show raw 0 values AND document pipeline median imputation
    by_name = {c["name"]: c for c in exp["contributions"]}
    assert by_name["Insulin"]["raw_value"] == 0.0
    assert "median" in by_name["Insulin"]["value_note"].lower()
    assert by_name["SkinThickness"]["raw_value"] == 0.0
    assert "median" in by_name["SkinThickness"]["value_note"].lower()


def test_breast_cancer_shap_kernel_explainer_and_30_feature_mapping():
    """Verify Breast Cancer RBF SVM uses KernelExplainer over all 30 ordered WDBC features."""
    from app import breast_cancer_feature_columns, breast_cancer_pipeline
    from xai import explain_breast_cancer_prediction

    rec = _sample_bc_record()
    exp1 = explain_breast_cancer_prediction(rec, patient_id=rec["patient_id"], use_cache=False)
    exp2 = explain_breast_cancer_prediction(rec, patient_id=rec["patient_id"], use_cache=False)

    assert exp1["available"] is True
    assert "KernelExplainer" in exp1["explainer_name"]
    assert exp1["feature_count"] == len(breast_cancer_feature_columns) == 30
    assert exp1["positive_class_label"] == "Malignant Profile"

    raw_df = pd.DataFrame([{c: rec[c] for c in breast_cancer_feature_columns}])[breast_cancer_feature_columns]
    pos_idx = list(breast_cancer_pipeline.classes_).index(1)
    expected_prob = float(breast_cancer_pipeline.predict_proba(raw_df)[0][pos_idx])

    reconstructed = exp1["base_value"] + sum(c["shap_value"] for c in exp1["contributions"])
    assert abs(reconstructed - expected_prob) < 1e-2

    # Deterministic SHAP reproducibility when called uncached on same inputs
    v1 = {c["name"]: c["shap_value"] for c in exp1["contributions"]}
    v2 = {c["name"]: c["shap_value"] for c in exp2["contributions"]}
    assert v1 == v2


def test_explanation_caching_and_isolation_and_version_invalidation():
    """Verify LRU caching hits on repeat lookups, isolates different patients, and invalidates cleanly."""
    from xai import clear_xai_cache, explain_heart_prediction, get_xai_cache_stats

    clear_xai_cache()
    rec_a = _sample_heart_record()
    first = explain_heart_prediction(rec_a, patient_id="PID_CACHE_A", use_cache=True)
    assert first["cache_hit"] is False

    second = explain_heart_prediction(rec_a, patient_id="PID_CACHE_A", use_cache=True)
    assert second["cache_hit"] is True
    assert second["contributions"] == first["contributions"]

    # Same feature payload under a different patient ID must NOT collide or claim hit for wrong ID
    third = explain_heart_prediction(rec_a, patient_id="PID_CACHE_B", use_cache=True)
    assert third["cache_hit"] is False

    # Different features under PID_CACHE_A must recompute (feature_fingerprint mismatch)
    modified_a = dict(rec_a, chol=160, cp=1, oldpeak=0.0)
    fourth = explain_heart_prediction(modified_a, patient_id="PID_CACHE_A", use_cache=True)
    assert fourth["cache_hit"] is False
    assert fourth["predicted_probability"] != first["predicted_probability"]

    stats = get_xai_cache_stats()
    assert stats["size"] >= 3


def test_invalid_inputs_and_missing_models_fail_cleanly():
    """Verify NaN/Inf/missing features and missing model files raise controlled XAI errors."""
    from xai import (
        XAIModelUnavailableError,
        XAIValidationError,
        explain_breast_cancer_prediction,
        explain_diabetes_prediction,
        explain_heart_prediction,
    )

    bad_heart = _sample_heart_record()
    bad_heart["chol"] = float("nan")
    with pytest.raises(XAIValidationError):
        explain_heart_prediction(bad_heart, use_cache=False)

    bad_diab = _sample_diabetes_record()
    bad_diab["glucose"] = None
    with pytest.raises(XAIValidationError):
        explain_diabetes_prediction(bad_diab, use_cache=False)

    bad_bc = _sample_bc_record()
    bad_bc["mean_radius"] = "not-a-number"
    with pytest.raises(XAIValidationError):
        explain_breast_cancer_prediction(bad_bc, use_cache=False)

    with pytest.raises(XAIModelUnavailableError):
        explain_heart_prediction(_sample_heart_record(), models_dir=PROJECT_ROOT, use_cache=False)


def test_routes_auth_historical_retrieval_png_pdf_and_error_resilience():
    """End-to-end Flask tests across prediction, history/detail, XAI routes, PNGs, PDFs, and failures."""
    from app import app, feature_columns
    from database import get_db_connection

    client = _auth_client()
    unauth = app.test_client()

    # 1. Submit predictions through all 3 routes and capture generated IDs cleanly
    res_h = client.post(
        "/predict",
        data={
            "patient_name": "Heart XAI Patient",
            "age": "63",
            "sex": "Male",
            "cp": "Asymptomatic",
            "trestbps": "145",
            "chol": "286",
            "fbs": "No",
            "restecg": "Left Ventricular Hypertrophy",
            "thalach": "108",
            "exang": "Yes",
            "oldpeak": "2.6",
            "slope": "Flat",
            "ca": "2",
            "thal": "Reversible Defect",
            "csrf_token": "test_csrf_token",
        },
    )
    assert res_h.status_code == 200
    html_h = res_h.get_data(as_text=True)
    assert "Explainable AI (SHAP)" in html_h
    assert "SHAP LinearExplainer" in html_h

    res_d = client.post(
        "/diabetes/predict",
        data={
            "patient_name": "Diabetes XAI Patient",
            "age": "50",
            "pregnancies": "6",
            "glucose": "168",
            "blood_pressure": "82",
            "skin_thickness": "0",
            "insulin": "0",
            "bmi": "34.8",
            "dpf": "0.72",
            "csrf_token": "test_csrf_token",
        },
    )
    assert res_d.status_code == 200
    html_d = res_d.get_data(as_text=True)
    assert "Explainable AI (SHAP)" in html_d
    assert "TreeExplainer" in html_d

    bc_sample = _sample_bc_record()
    bc_post = {k: str(v) for k, v in bc_sample.items() if k not in ("patient_id",)}
    bc_post["patient_name"] = "Cancer XAI Patient"
    bc_post["csrf_token"] = "test_csrf_token"
    res_b = client.post("/breast_cancer/predict", data=bc_post)
    assert res_b.status_code == 200
    html_b = res_b.get_data(as_text=True)
    assert "Explainable AI (SHAP)" in html_b
    assert "KernelExplainer" in html_b

    # Read actual stored IDs from isolated SQLite DB
    conn = get_db_connection()
    try:
        h_pid = conn.execute("SELECT patient_id FROM patients ORDER BY id DESC LIMIT 1").fetchone()[0]
        d_pid = conn.execute("SELECT patient_id FROM diabetes_patients ORDER BY id DESC LIMIT 1").fetchone()[0]
        b_pid = conn.execute("SELECT patient_id FROM breast_cancer_patients ORDER BY id DESC LIMIT 1").fetchone()[0]
    finally:
        conn.close()

    # 2. Historical patient detail + dedicated XAI view + JSON + PNG waterfall + PDF report
    for disease, detail_url, pdf_url, pid in (
        ("heart", f"/patient/{h_pid}", f"/download_report/{h_pid}", h_pid),
        ("diabetes", f"/diabetes/patient/{d_pid}", f"/diabetes/download_report/{d_pid}", d_pid),
        ("breast_cancer", f"/breast_cancer/patient/{b_pid}", f"/breast_cancer/download_report/{b_pid}", b_pid),
    ):
        assert unauth.get(f"/xai/{disease}/{pid}").status_code == 302
        assert unauth.get(f"/xai/{disease}/{pid}?format=json").status_code == 401
        assert unauth.get(f"/xai/{disease}/{pid}/waterfall.png").status_code == 401

        detail_res = client.get(detail_url)
        assert detail_res.status_code == 200
        detail_html = detail_res.get_data(as_text=True)
        assert "Feature Contribution Table" in detail_html
        assert "SHAP Waterfall Progression" in detail_html

        xai_res = client.get(f"/xai/{disease}/{pid}")
        assert xai_res.status_code == 200
        xai_html = xai_res.get_data(as_text=True)
        assert "Individual Patient SHAP Explanation" in xai_html
        assert "How to Interpret This SHAP Analysis" in xai_html

        json_res = client.get(f"/xai/{disease}/{pid}?format=json")
        assert json_res.status_code == 200
        payload = json_res.get_json()
        assert payload["available"] is True
        assert payload["patient_id"] == pid
        assert len(payload["top_features"]) == 5

        png_res = client.get(f"/xai/{disease}/{pid}/waterfall.png")
        assert png_res.status_code == 200
        assert png_res.mimetype == "image/png"
        assert png_res.data.startswith(b"\x89PNG")

        pdf_res = client.get(pdf_url)
        assert pdf_res.status_code == 200
        assert pdf_res.data.startswith(b"%PDF-")

    # 3. Cross-disease isolation and invalid identifier validation
    assert client.get(f"/xai/heart/{d_pid}").status_code == 404
    assert client.get(f"/xai/diabetes/{h_pid}?format=json").status_code == 404
    assert client.get("/xai/heart/NON_EXISTENT_ID").status_code == 404
    assert client.get("/xai/heart/bad$id").status_code == 400
    assert client.get("/xai/unknown_disease/PID123").status_code == 404

    # 4. Global cohort SHAP endpoints + analytics pages
    for disease, analytics_url in (
        ("heart", "/analytics/heart"),
        ("diabetes", "/analytics/diabetes"),
        ("breast_cancer", "/analytics/breast_cancer"),
    ):
        assert unauth.get(f"/xai/global/{disease}?format=json").status_code == 401
        g_json = client.get(f"/xai/global/{disease}?format=json")
        assert g_json.status_code == 200
        g_data = g_json.get_json()
        assert g_data["available"] is True
        assert len(g_data["features"]) >= 8

        g_png = client.get(f"/xai/global/{disease}/summary.png")
        assert g_png.status_code == 200
        assert g_png.data.startswith(b"\x89PNG")

        a_res = client.get(analytics_url)
        assert a_res.status_code == 200
        assert "Global SHAP Feature Importance" in a_res.get_data(as_text=True)

    # 5. Explainer failure preserves original clinical prediction safely
    with patch("app.explain_patient_record", side_effect=RuntimeError("Simulated SHAP failure")):
        fail_h = client.post(
            "/predict",
            data={
                "patient_name": "Fallback Heart Subject",
                "age": "58",
                "sex": "Male",
                "cp": "Non-Anginal Pain",
                "trestbps": "130",
                "chol": "240",
                "fbs": "No",
                "restecg": "Normal",
                "thalach": "150",
                "exang": "No",
                "oldpeak": "1.2",
                "slope": "Flat",
                "ca": "0",
                "thal": "Normal",
                "csrf_token": "test_csrf_token",
            },
        )
        assert fail_h.status_code == 200
        fail_html = fail_h.get_data(as_text=True)
        assert "Fallback Heart Subject" in fail_html
        assert "SHAP explanation is temporarily unavailable" in fail_html

        json_fail = client.get(f"/xai/heart/{h_pid}?format=json")
        assert json_fail.status_code == 503
        assert json_fail.get_json()["available"] is False


def test_zero_innerhtml_in_xai_and_updated_templates():
    """Maintain strict XSS hygiene across all new and updated SHAP templates."""
    template_paths = [
        "templates/shap_explanation.html",
        "templates/partials/shap_patient_panel.html",
        "templates/partials/shap_global_panel.html",
        "templates/result.html",
        "templates/diabetes_result.html",
        "templates/breast_cancer_result.html",
        "templates/patient_detail.html",
        "templates/diabetes_patient_detail.html",
        "templates/breast_cancer_patient_detail.html",
        "templates/heart_analytics.html",
        "templates/diabetes_analytics.html",
        "templates/breast_cancer_analytics.html",
    ]
    for rel_path in template_paths:
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "innerHTML" not in content, f"Forbidden innerHTML found in {rel_path}"


def test_shap_reference_artifact_uses_compact_heart_centroids():
    """Verify shap_reference.pkl stores compact 40-centroid Heart background instead of 216 raw rows."""
    ref_path = os.path.join(PROJECT_ROOT, "models", "shap_reference.pkl")
    ref = joblib.load(ref_path)

    heart_ref = ref["heart"]
    assert "background_scaled" not in heart_ref
    assert "background_data" in heart_ref
    assert "background_weights" in heart_ref
    assert heart_ref["background_data"].shape == (40, 13)
    assert heart_ref["background_weights"].shape == (40,)
    assert int(heart_ref["background_weights"].sum()) == 216
    assert np.all(heart_ref["background_weights"] > 0)

    bc_ref = ref["breast_cancer"]
    assert bc_ref["background_data"].shape == (40, 30)
    assert bc_ref["background_weights"].shape == (40,)
    assert "global_summary" in ref["diabetes"]
