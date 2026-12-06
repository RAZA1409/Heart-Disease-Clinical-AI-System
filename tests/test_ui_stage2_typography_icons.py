"""
Verification Suite: UI Redesign Stage 2 — P1 Typography, Iconography & Visual Hierarchy

Verifies:
1. Google Fonts loads Plus Jakarta Sans alongside Inter; main.css defines --font-heading,
   --font-sans, ambient auth backdrop, dashboard visual hierarchy, and preserves Mist Blue
   & Soft Lavender palette plus Stage 1 a11y rules.
2. Dashboard, analytics, prediction, result, and patient detail pages use unified inline
   SVG icons (ui-svg-icon) without decorative UI emojis.
3. Clinical warning/verification indicators, prediction result contracts, Stage 1
   accessibility features, and zero innerHTML remain strictly intact.
"""

import html as html_lib
import os
import shutil
import tempfile
import unittest
from werkzeug.security import generate_password_hash

from app import app
from database import get_db_connection, init_db


class UIStage2TypographyAndIconsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig_testing = app.config.get("TESTING")
        cls.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        cls.orig_db_path = os.environ.get("DATABASE_PATH")
        cls.temp_dir = None

        try:
            app.config["TESTING"] = True
            app.config["WTF_CSRF_ENABLED"] = False

            cls.temp_dir = tempfile.mkdtemp(prefix="ui_stage2_p1_")
            cls.test_db = os.path.join(cls.temp_dir, "stage2_p1.db")
            os.environ["DATABASE_PATH"] = cls.test_db
            init_db()

            cls.heart_pid = "PID_STAGE2_HEART_01"
            cls.diab_pid = "DPID_STAGE2_DIAB_01"
            cls.bc_pid = "BCP_STAGE2_BC_01"

            conn = get_db_connection()
            try:
                conn.execute("DELETE FROM users")
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    ("admin", generate_password_hash("Stage2Test@2026")),
                )
                conn.execute(
                    """
                    INSERT INTO patients (
                        patient_id, patient_name, age, sex, cp, trestbps, chol, fbs,
                        restecg, thalach, exang, oldpeak, slope, ca, thal,
                        result, probability, risk_level, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cls.heart_pid, "Stage2 Heart Subject", 56, 1, 2, 134, 224, 0,
                        1, 145, 0, 1.2, 1, 1, 2,
                        "Present", 55.0, "MODERATE", "2026-12-06 12:00:00",
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO diabetes_patients (
                        patient_id, patient_name, age, pregnancies, glucose, blood_pressure,
                        skin_thickness, insulin, bmi, dpf, result, probability, risk_level, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cls.diab_pid, "Stage2 Diabetes Subject", 45, 2, 132.0, 80.0,
                        24.0, 95.0, 27.8, 0.42, "Non-Diabetic", 38.0, "MODERATE", "2026-12-06 12:05:00",
                    ),
                )
                bc_cols = (
                    "patient_id, patient_name, age, mean_radius, mean_texture, mean_perimeter, mean_area, "
                    "mean_smoothness, mean_compactness, mean_concavity, mean_concave_points, mean_symmetry, mean_fractal_dimension, "
                    "radius_error, texture_error, perimeter_error, area_error, smoothness_error, compactness_error, "
                    "concavity_error, concave_points_error, symmetry_error, fractal_dimension_error, "
                    "worst_radius, worst_texture, worst_perimeter, worst_area, worst_smoothness, worst_compactness, "
                    "worst_concavity, worst_concave_points, worst_symmetry, worst_fractal_dimension, "
                    "result, probability, risk_level, timestamp"
                )
                placeholders = ",".join(["?"] * 37)
                conn.execute(
                    f"INSERT INTO breast_cancer_patients ({bc_cols}) VALUES ({placeholders})",
                    (
                        cls.bc_pid, "Stage2 Breast Subject", 49,
                        13.1, 17.5, 84.0, 520.0, 0.09, 0.08, 0.05, 0.03, 0.18, 0.06,
                        0.30, 0.95, 2.0, 24.0, 0.006, 0.016, 0.018, 0.008, 0.019, 0.003,
                        14.8, 22.0, 96.0, 660.0, 0.12, 0.19, 0.15, 0.08, 0.26, 0.075,
                        "Benign", 22.5, "LOW", "2026-12-06 12:10:00",
                    ),
                )
                conn.execute(
                    f"INSERT INTO breast_cancer_patients ({bc_cols}) VALUES ({placeholders})",
                    (
                        "BCP_STAGE2_MAL_02", "Stage2 Breast Malignant", 59,
                        19.8, 23.6, 130.0, 1220.0, 0.112, 0.20, 0.23, 0.125, 0.21, 0.068,
                        0.79, 1.45, 5.4, 90.0, 0.008, 0.042, 0.055, 0.019, 0.024, 0.0048,
                        24.1, 30.8, 160.0, 1790.0, 0.15, 0.41, 0.50, 0.21, 0.33, 0.091,
                        "Malignant", 91.5, "HIGH", "2026-12-06 12:12:00",
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "orig_db_path"):
            if cls.orig_db_path is not None:
                os.environ["DATABASE_PATH"] = cls.orig_db_path
            else:
                os.environ.pop("DATABASE_PATH", None)
        if hasattr(cls, "orig_testing"):
            app.config["TESTING"] = cls.orig_testing
        if hasattr(cls, "orig_csrf"):
            app.config["WTF_CSRF_ENABLED"] = cls.orig_csrf
        if getattr(cls, "temp_dir", None) and os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def get_auth_client(self):
        client = app.test_client()
        with client.session_transaction() as sess:
            sess["user"] = "admin"
            sess["csrf_token"] = "valid_csrf_token"
        return client

    def test_01_typography_and_css_hierarchy_preserved(self):
        client = self.get_auth_client()
        dash_html = client.get("/dashboard").get_data(as_text=True)
        self.assertIn("Plus+Jakarta+Sans", dash_html)
        self.assertIn("Inter", dash_html)

        css_res = client.get("/static/css/main.css")
        self.assertEqual(css_res.status_code, 200)
        css = css_res.get_data(as_text=True)
        css_res.close()

        for token in (
            "--font-heading:",
            "--font-sans:",
            ".auth-shell::before",
            ".section-title::after",
            ".title-icon-badge",
            ".kpi-value.kpi-value-compact",
            "#EAF0F7",
            "#DFE8F3",
            "#F8FAFD",
            "#5B7FA6",
            "#968ABF",
            "#1F293D",
            "@media (prefers-reduced-motion: reduce)",
        ):
            self.assertIn(token, css)

    def test_02_dashboard_and_analytics_use_svg_icons_without_decorative_emojis(self):
        client = self.get_auth_client()
        decorative_emojis = ("🏥", "👥", "🎯", "📈", "⚖️", "📅", "🫀", "🩸", "🎗️")

        for route in ("/dashboard", "/analytics/heart", "/analytics/diabetes", "/analytics/breast_cancer"):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            decoded = html_lib.unescape(html)
            self.assertIn("ui-svg-icon", html)
            for emoji in decorative_emojis:
                self.assertNotIn(emoji, html, f"Decorative emoji {emoji} should be replaced on {route}")
                self.assertNotIn(emoji, decoded, f"Decorative emoji {emoji} entity should be replaced on {route}")

        # Clinical verification/warning indicators on analytics remain preserved
        bc_html = html_lib.unescape(client.get("/analytics/breast_cancer").get_data(as_text=True))
        self.assertIn("Benchmark Verified", bc_html)
        self.assertIn("⚠️ Malignant", bc_html)
        self.assertIn("✔ Benign", bc_html)

    def test_03_forms_and_details_use_svg_banner_icons_without_regressions(self):
        client = self.get_auth_client()
        for route in ("/predict_page", "/diabetes/predict", "/breast_cancer/predict"):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn("ui-svg-icon", html)
            self.assertIn("Clinical Decision Support Protocol", html)

        for route in (
            f"/patient/{self.heart_pid}",
            f"/diabetes/patient/{self.diab_pid}",
            f"/breast_cancer/patient/{self.bc_pid}",
        ):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn("ui-svg-icon", html)
            self.assertIn("Clinical Decision Support:", html)

    def test_04_result_templates_use_svg_badges_and_preserve_clinical_warnings(self):
        with app.test_request_context():
            from flask import render_template

            heart_html = html_lib.unescape(render_template(
                "result.html",
                patient_name="Test Subject",
                patient_id="PID_RES_1",
                probability=78.4,
                prediction="Present",
                risk_level="HIGH",
                timestamp="2026-12-06 12:15:00",
            ))
            self.assertIn("ui-svg-icon", heart_html)
            self.assertIn("AI Clinical Assessment Result", heart_html)
            self.assertIn("⚠️", heart_html)
            self.assertNotIn("🫀", heart_html)
            self.assertNotIn("⚕️", heart_html)

            diab_html = html_lib.unescape(render_template(
                "diabetes_result.html",
                patient_name="Test Subject",
                patient_id="DPID_RES_1",
                probability=74.0,
                prediction="Present",
                risk_level="HIGH",
            ))
            self.assertIn("ui-svg-icon", diab_html)
            self.assertIn("⚠️", diab_html)
            self.assertNotIn("🩸", diab_html)
            self.assertNotIn("⚕️", diab_html)

            bc_html = html_lib.unescape(render_template(
                "breast_cancer_result.html",
                patient_name="Test Subject",
                patient_id="BCP_RES_1",
                probability=82.0,
                prediction="Malignant",
                risk_level="HIGH",
            ))
            self.assertIn("ui-svg-icon", bc_html)
            self.assertIn("⚠️", bc_html)
            self.assertNotIn("🎗️", bc_html)
            self.assertNotIn("⚕️", bc_html)

    def test_05_zero_innerhtml_across_stage2_files(self):
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            "templates/partials/icons.html",
            "templates/dashboard.html",
            "templates/heart_analytics.html",
            "templates/diabetes_analytics.html",
            "templates/breast_cancer_analytics.html",
            "templates/predict.html",
            "templates/diabetes_predict.html",
            "templates/breast_cancer_predict.html",
            "templates/result.html",
            "templates/diabetes_result.html",
            "templates/breast_cancer_result.html",
            "templates/patient_detail.html",
            "templates/diabetes_patient_detail.html",
            "templates/breast_cancer_patient_detail.html",
        ):
            with open(os.path.join(proj_root, rel), "r", encoding="utf-8") as f:
                self.assertNotIn("innerHTML", f.read(), f"Forbidden innerHTML in {rel}")


if __name__ == "__main__":
    unittest.main()
