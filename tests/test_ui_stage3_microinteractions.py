"""
Verification Suite: UI Redesign Stage 3 — P2 Subtle Micro-interactions & Animations

Verifies:
1. CSS motion tokens (--ease-standard, --motion-fast/base/slow) and restrained transitions
   for buttons, interactive cards, KPI cards, chart containers, sidebar navigation & active states,
   modals, dropdowns, expandable sections, and AI Assistant open/close/minimize interactions.
2. Global @media (prefers-reduced-motion: reduce) coverage including transition-delay reset,
   transform neutralization, and Chart.defaults.animation guard in base.html.
3. Expandable clinical disclosure section on patient detail view (starting open) and AI
   Assistant class-driven transitions without blocking essential interaction.
4. Mobile smooth bottom-sheet / touch-safe hover media queries and zero innerHTML usage.
"""

import os
import re
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from werkzeug.security import generate_password_hash

from app import app
from database import get_db_connection, init_db


class UIStage3MicrointeractionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig_testing = app.config.get("TESTING")
        cls.orig_csrf = app.config.get("WTF_CSRF_ENABLED")
        cls.orig_db_path = os.environ.get("DATABASE_PATH")
        cls.temp_dir = None

        try:
            app.config["TESTING"] = True

            cls.temp_dir = tempfile.mkdtemp(prefix="ui_stage3_p2_")
            cls.test_db = os.path.join(cls.temp_dir, "stage3_p2.db")
            os.environ["DATABASE_PATH"] = cls.test_db
            init_db()

            cls.heart_pid = "PID_STAGE3_HEART_01"
            cls.diab_pid = "DPID_STAGE3_DIAB_01"
            cls.bc_pid = "BCP_STAGE3_BC_01"

            conn = get_db_connection()
            try:
                conn.execute("DELETE FROM users")
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    ("admin", generate_password_hash("Stage3Test@2026")),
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
                        cls.heart_pid, "Stage3 Heart Subject", 54, 1, 2, 128, 212, 0,
                        0, 152, 0, 0.8, 1, 0, 2,
                        "Absent", 21.5, "LOW", "2026-12-06 14:00:00",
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
                        cls.diab_pid, "Stage3 Diabetes Subject", 47, 1, 126.0, 78.0,
                        22.0, 90.0, 26.4, 0.35, "Non-Diabetic", 29.0, "LOW", "2026-12-06 14:05:00",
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
                        cls.bc_pid, "Stage3 Breast Subject", 46,
                        12.4, 16.8, 80.0, 480.0, 0.088, 0.075, 0.045, 0.025, 0.175, 0.059,
                        0.28, 0.90, 1.9, 22.0, 0.0055, 0.015, 0.017, 0.007, 0.018, 0.0029,
                        14.1, 21.0, 91.0, 610.0, 0.115, 0.18, 0.14, 0.072, 0.25, 0.071,
                        "Benign", 18.0, "LOW", "2026-12-06 14:10:00",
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

    def test_01_motion_tokens_and_transition_coverage(self):
        client = self.get_auth_client()
        css_res = client.get("/static/css/main.css")
        self.assertEqual(css_res.status_code, 200)
        css = css_res.get_data(as_text=True)
        css_res.close()

        # Balanced brace check in stylesheet
        self.assertEqual(css.count("{"), css.count("}"), "Unbalanced curly braces in main.css")

        # Preserve Stage 1 & Stage 2 Mist Blue / Soft Lavender palette & typography
        for token in (
            "#EAF0F7", "#DFE8F3", "#F8FAFD", "#5B7FA6", "#968ABF", "#1F293D",
            "--font-sans", "--font-heading", ".ui-svg-icon", ".auth-shell::before",
        ):
            self.assertIn(token, css)

        # Stage 3 restrained timing tokens & component selectors/keyframes
        for expected in (
            "--ease-standard: cubic-bezier(0.22, 1, 0.36, 1)",
            "--motion-fast: 150ms",
            "--motion-base: 200ms",
            "--motion-slow: 260ms",
            ".btn:active:not(:disabled)",
            ".btn:focus-visible:hover",
            ".kpi-card",
            ".disease-card",
            ".biomarker-card",
            ".nav-item::before",
            ".nav-item.is-active::before",
            ".sidebar-backdrop",
            ".chart-card",
            ".chart-canvas-container",
            "@keyframes uiChartFade",
            ".ui-modal-backdrop.is-visible .ui-modal",
            "details.clinical-disclosure",
            "summary.clinical-disclosure-summary",
            ".disclosure-chevron",
            "@keyframes uiDisclosureReveal",
            ".ai-chat-backdrop",
            ".ai-chat-button.is-minimized",
            "@keyframes aiChatDock",
            ".ai-chat-box.is-minimizing",
            ".ai-chat-box.is-open",
            "@keyframes aiMsgEnter",
            "@media (hover: hover)",
        ):
            self.assertIn(expected, css, f"Expected Stage 3 CSS contract missing: {expected}")

        # Verify LVHA / :active precedence so hover rules never block active button press
        btn_hover_pos = css.index(".btn-primary:hover:not(:disabled):not(:focus-visible)")
        btn_active_pos = css.rindex(".btn:active:not(:disabled)")
        self.assertGreater(btn_active_pos, btn_hover_pos)

        chat_hover_pos = css.index(".ai-chat-button:hover")
        chat_active_pos = css.rindex(".ai-chat-button:active")
        self.assertGreater(chat_active_pos, chat_hover_pos)

    def test_02_reduced_motion_and_modal_a11y_contract(self):
        client = self.get_auth_client()
        css_res = client.get("/static/css/main.css")
        css = css_res.get_data(as_text=True)
        css_res.close()

        reduced_idx = css.index("@media (prefers-reduced-motion: reduce)")
        print_idx = css.index("@media print", reduced_idx)
        reduced_block = css[reduced_idx:print_idx]
        for rule in (
            "animation-duration: 0.01ms !important",
            "animation-iteration-count: 1 !important",
            "transition-duration: 0.01ms !important",
            "transition-delay: 0s !important",
            "scroll-behavior: auto !important",
            "transform: none !important",
            ".ui-modal",
            ".ai-chat-box",
            ".clinical-disclosure-body",
        ):
            self.assertIn(rule, reduced_block)

        dash_html = client.get("/dashboard").get_data(as_text=True)
        self.assertIn("prefers-reduced-motion: reduce", dash_html)
        self.assertIn("Chart.defaults.animation = false", dash_html)
        self.assertIn("Chart.defaults.transitions.active.animation.duration = 0", dash_html)
        self.assertRegex(dash_html, r'id="confirmDeleteBackdrop"[^>]*\bhidden\b[^>]*\binert\b')

        js_res = client.get("/static/js/ui-a11y.js")
        self.assertEqual(js_res.status_code, 200)
        js_body = js_res.get_data(as_text=True)
        js_res.close()
        self.assertIn("backdrop.inert = false", js_body)
        self.assertIn("backdrop.inert = true", js_body)
        self.assertIn("backdrop.hidden = true", js_body)
        self.assertIn("event.submitter", js_body)
        self.assertIn("!dialog.contains(document.activeElement)", js_body)

    def test_03_expandable_disclosure_and_all_detail_pages(self):
        client = self.get_auth_client()

        for route in (
            "/dashboard",
            "/history",
            "/diabetes/history",
            "/breast_cancer/history",
            "/analytics/heart",
            "/analytics/diabetes",
            "/analytics/breast_cancer",
            "/predict_page",
            "/diabetes_predict_page",
            "/breast_cancer_predict_page",
        ):
            res = client.get(route)
            self.assertEqual(res.status_code, 200, f"Expected 200 OK on {route}")

        detail_html = client.get(f"/patient/{self.heart_pid}").get_data(as_text=True)
        self.assertRegex(detail_html, r'<details[^>]*class="[^"]*clinical-disclosure[^"]*"[^>]*\bopen\b')
        self.assertIn("clinical-disclosure-summary", detail_html)
        self.assertIn("Clinical Parameter Overview (13 Features)", detail_html)
        self.assertIn("Clinical Decision Support:", detail_html)
        self.assertIn("Clinical Risk Alerts", detail_html)
        self.assertIn("disclosure-chevron", detail_html)
        self.assertIn("ui-svg-icon", detail_html)

        for route, expected_heading in (
            (f"/diabetes/patient/{self.diab_pid}", "Clinical Risk Alerts"),
            (f"/breast_cancer/patient/{self.bc_pid}", "Clinical Risk Alerts"),
        ):
            res = client.get(route)
            self.assertEqual(res.status_code, 200)
            body = res.get_data(as_text=True)
            self.assertIn("ui-svg-icon", body)
            self.assertIn("Clinical Decision Support:", body)
            self.assertIn(expected_heading, body)

    @patch("app.gemini_client")
    def test_04_ai_assistant_transitions_and_preserved_api_behavior(self, mock_gemini):
        mock_response = MagicMock()
        mock_response.text = "Low risk educational explanation grounded in stored record."
        mock_response.candidates = []
        mock_gemini.models.generate_content.return_value = mock_response

        client = self.get_auth_client()
        page_html = client.get(f"/patient/{self.heart_pid}").get_data(as_text=True)

        self.assertRegex(page_html, r'id="aiChatBox"[^>]*\baria-hidden="true"[^>]*\binert\b')
        self.assertIn("chatBox.inert = false", page_html)
        self.assertIn("chatBox.inert = true", page_html)
        self.assertIn('chatBox.classList.remove("is-minimizing")', page_html)
        self.assertIn('chatBox.classList.toggle("is-minimizing", isMinimized)', page_html)
        self.assertIn("if (isOpen && inputEl) inputEl.focus()", page_html)
        self.assertIn('backdrop.setAttribute("aria-hidden", showMobileBackdrop ? "false" : "true")', page_html)

        res = client.post("/ai_assistant", json={
            "patient_id": self.heart_pid,
            "disease_type": "heart",
            "message": "Why is this patient low risk?",
            "csrf_token": "valid_csrf_token",
        })
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertIn("Low risk educational explanation", payload.get("reply", ""))

    def test_05_mobile_bottom_sheet_transitions_and_zero_innerhtml(self):
        client = self.get_auth_client()
        css_res = client.get("/static/css/main.css")
        css = css_res.get_data(as_text=True)
        css_res.close()

        sheet_anchor = css.index(".ai-sheet-handle")
        reduced_idx = css.index("@media (prefers-reduced-motion: reduce)")
        mobile_chatbot_block = css[sheet_anchor:reduced_idx]
        self.assertIn("transform: translateY(100%)", mobile_chatbot_block)
        self.assertIn(".ai-chat-box.is-open", mobile_chatbot_block)
        self.assertIn("transform: translateY(0)", mobile_chatbot_block)
        self.assertIn(".ai-chat-button.is-hidden-mobile", mobile_chatbot_block)
        self.assertIn("pointer-events: none", mobile_chatbot_block)

        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            "static/js/ui-a11y.js",
            "templates/base.html",
            "templates/partials/icons.html",
            "templates/patient_detail.html",
            "templates/ai_chatbot.html",
        ):
            with open(os.path.join(proj_root, rel), "r", encoding="utf-8") as f:
                self.assertNotIn("innerHTML", f.read(), f"Forbidden innerHTML in {rel}")


if __name__ == "__main__":
    unittest.main()
