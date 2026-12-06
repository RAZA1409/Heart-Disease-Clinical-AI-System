"""
Verification Suite: UI Redesign Stage 1 — P0 Accessibility & Keyboard UX

Verifies:
1. Skip-to-content links and #main-content landmark on shell & auth views.
2. Global :focus-visible rules, @media (prefers-reduced-motion: reduce), and accessible modal CSS.
3. aria-current="page" markers on active sidebar navigation and analytics switcher tabs.
4. Keyboard-navigable history rows (tabindex="0", data-href, aria-label) and non-blocking CSRF-intact delete forms across Heart, Diabetes, and Breast Cancer modules.
5. Accessible auth password toggle attributes and zero innerHTML across Stage 1 JS/templates.
"""

import os
import shutil
import tempfile
import unittest
from werkzeug.security import generate_password_hash

from app import app
from database import get_db_connection, init_db


class UIStage1AccessibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig_testing = app.config.get("TESTING")
        cls.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        cls.orig_db_path = os.environ.get("DATABASE_PATH")
        cls.temp_dir = None

        try:
            app.config["TESTING"] = True
            app.config["WTF_CSRF_ENABLED"] = False

            cls.temp_dir = tempfile.mkdtemp(prefix="ui_stage1_a11y_")
            cls.test_db = os.path.join(cls.temp_dir, "stage1_a11y.db")
            os.environ["DATABASE_PATH"] = cls.test_db
            init_db()

            cls.heart_pid = "PID_A11Y_HEART_01"
            cls.diab_pid = "DPID_A11Y_DIAB_01"
            cls.bc_pid = "BCP_A11Y_BC_01"

            conn = get_db_connection()
            try:
                conn.execute("DELETE FROM users")
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    ("admin", generate_password_hash("Stage1Test@2026")),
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
                        cls.heart_pid, "A11y Heart Subject", 52, 1, 2, 124, 198, 0,
                        0, 152, 0, 0.5, 1, 0, 2,
                        "Absent", 18.0, "LOW", "2026-12-06 10:00:00",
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
                        cls.diab_pid, "A11y Diabetes Subject", 41, 1, 118.0, 76.0,
                        22.0, 90.0, 26.5, 0.34, "Non-Diabetic", 24.0, "LOW", "2026-12-06 10:05:00",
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
                        cls.bc_pid, "A11y Breast Subject", 47,
                        12.1, 15.8, 78.2, 452.0, 0.088, 0.072, 0.032, 0.021, 0.175, 0.061,
                        0.28, 0.92, 1.9, 20.5, 0.006, 0.015, 0.017, 0.007, 0.019, 0.003,
                        13.6, 20.1, 88.0, 565.0, 0.115, 0.16, 0.11, 0.062, 0.25, 0.074,
                        "Benign", 11.2, "LOW", "2026-12-06 10:10:00",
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

    def test_01_skip_link_and_main_landmark_on_shell_and_auth(self):
        unauth = app.test_client()
        for route in ("/login", "/forgot_password"):
            res = unauth.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn('href="#main-content"', html)
            self.assertIn('class="skip-link', html)
            self.assertIn('<main id="main-content"', html)
            self.assertIn("js/ui-a11y.js", html)

        client = self.get_auth_client()
        for route in ("/dashboard", "/history", "/change_password"):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn('href="#main-content"', html)
            self.assertIn('<main id="main-content"', html)

        js_res = client.get("/static/js/ui-a11y.js")
        self.assertEqual(js_res.status_code, 200)
        js_body = js_res.get_data(as_text=True)
        js_res.close()
        self.assertNotIn("innerHTML", js_body)

    def test_02_css_focus_visible_reduced_motion_and_modal_styles(self):
        client = self.get_auth_client()
        css_res = client.get("/static/css/main.css")
        self.assertEqual(css_res.status_code, 200)
        css = css_res.get_data(as_text=True)
        css_res.close()

        # Preserve Mist Blue & Soft Lavender palette tokens
        for hex_token in ("#EAF0F7", "#DFE8F3", "#F8FAFD", "#5B7FA6", "#968ABF", "#1F293D"):
            self.assertIn(hex_token, css)

        self.assertIn(".skip-link:focus-visible", css)
        self.assertIn(".btn:focus-visible", css)
        self.assertIn(".nav-item:focus-visible", css)
        self.assertIn(".switcher-tab:focus-visible", css)
        self.assertIn("tr.is-clickable:focus-visible", css)
        self.assertIn(".ui-modal-backdrop", css)
        self.assertIn(".ui-modal", css)
        self.assertIn("@media (prefers-reduced-motion: reduce)", css)

    def test_03_sidebar_and_analytics_tabs_have_aria_current(self):
        client = self.get_auth_client()
        for route in ("/dashboard", "/history", "/analytics/heart", "/analytics/diabetes", "/analytics/breast_cancer"):
            res = client.get(route)
            self.assertEqual(res.status_code, 200, f"Expected 200 OK on {route}")
            html = res.get_data(as_text=True)
            self.assertIn('aria-current="page"', html, f"Expected aria-current on {route}")

    def test_04_history_rows_keyboard_accessible_and_modal_delete_csrf_preserved(self):
        client = self.get_auth_client()

        for route, detail_prefix, delete_prefix, pid in (
            ("/history", "/patient/", "/delete/", self.heart_pid),
            ("/diabetes/history", "/diabetes/patient/", "/diabetes/delete/", self.diab_pid),
            ("/breast_cancer/history", "/breast_cancer/patient/", "/breast_cancer/delete/", self.bc_pid),
        ):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            html = res.get_data(as_text=True)
            self.assertIn('id="confirmDeleteBackdrop"', html)
            self.assertIn('role="alertdialog"', html)
            self.assertIn(f'data-href="{detail_prefix}{pid}"', html)
            self.assertIn('tabindex="0"', html)
            self.assertIn("data-confirm-delete=", html)
            self.assertNotIn("return confirm(", html)
            self.assertNotIn("window.location=", html)
            self.assertIn(f'action="{delete_prefix}{pid}"', html)

        # Confirm POST deletion with valid CSRF token still works cleanly
        del_res = client.post(
            f"/delete/{self.heart_pid}",
            data={"csrf_token": "valid_csrf_token"},
            follow_redirects=False,
        )
        self.assertEqual(del_res.status_code, 302)

    def test_05_auth_toggles_and_zero_innerhtml_across_stage1_files(self):
        client = self.get_auth_client()
        for route in ("/login", "/forgot_password", "/change_password"):
            html = client.get(route).get_data(as_text=True)
            self.assertIn('aria-pressed="false"', html)
        self.assertIn("togglePassword()", client.get("/login").get_data(as_text=True))

        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            "static/js/ui-a11y.js",
            "templates/base.html",
            "templates/partials/sidebar.html",
            "templates/history.html",
            "templates/diabetes_history.html",
            "templates/breast_cancer_history.html",
            "templates/login.html",
            "templates/forgot_password.html",
            "templates/change_password.html",
            "templates/heart_analytics.html",
            "templates/diabetes_analytics.html",
            "templates/breast_cancer_analytics.html",
        ):
            with open(os.path.join(proj_root, rel), "r", encoding="utf-8") as f:
                self.assertNotIn("innerHTML", f.read(), f"Forbidden innerHTML in {rel}")


if __name__ == "__main__":
    unittest.main()
