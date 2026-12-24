"""Exercise the Streamlit controls against the trained model artifacts."""

import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import train_er_wait_time as er


def dashboard():
    return AppTest.from_file(str(er.SCRIPT_DIR / "app.py"), default_timeout=30).run()


def result(app):
    return next(e.proto.body for e in app.get("html") if 'class="result"' in e.proto.body)


class DashboardTests(unittest.TestCase):
    def test_tabs_and_estimates(self):
        app = dashboard()
        self.assertFalse(app.error or app.exception)
        self.assertEqual(len(app.tabs), 3)
        self.assertFalse(app.warning)
        for key, name in er.NAMES.items():
            app.get("button_group")[1].set_value(key).run()
            self.assertIn(name, result(app))
            self.assertIn(f"{er.predict_wait_time({}, model=key):.1f} ", result(app))
        app.radio[0].set_value("Random Forest").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("imgs")), 2)

    def test_model_selection_survives_input_changes(self):
        app = dashboard()
        app.get("button_group")[1].set_value("rf").run()
        app.slider[0].set_value(26).run()
        self.assertIn("Random Forest", result(app))
        app.button[0].click().run()
        self.assertIn("Random Forest", result(app))
        self.assertEqual(app.slider[0].value, 45)

    def test_zero_warning_and_reset(self):
        app = dashboard()
        app.slider[0].set_value(0)
        app.slider[1].set_value(0).run()
        self.assertIn("Simulation rule", result(app))
        self.assertIn('class="estimate" aria-live="polite">0.0 ', result(app))
        self.assertIn("Occupied beds", app.warning[0].value)
        app.button[0].click().run()
        self.assertFalse(app.warning)
        self.assertEqual(app.slider[0].value, 45)
        self.assertEqual(app.slider[1].value, 8)

    def test_switch_hospitals_and_warning(self):
        app = dashboard()
        app.selectbox[0].select("Union County Hospital").run()
        self.assertEqual([n.value for n in app.number_input], [2, 5])
        self.assertEqual(app.slider[0].value, 9)
        app.date_input[0].set_value(date(2026, 1, 15)).run()
        self.assertIn("Visit date", app.warning[0].value)
        self.assertFalse(app.exception)

    def test_missing_artifacts_explain_first_run(self):
        with patch.object(er, "METRICS_PATH", Path("missing_metrics.json")):
            app = dashboard()
            self.assertFalse(app.exception)
            self.assertIn("train_er_wait_time.py", app.code[0].value)
