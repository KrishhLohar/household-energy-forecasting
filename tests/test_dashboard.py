"""Exercise dashboard controls against an actual synthetic Parquet bundle."""

import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from energy_lab.__main__ import main

APP = Path(__file__).resolve().parents[1] / "app.py"


@unittest.skipUnless(
    all(find_spec(name) for name in ("numpy", "pyarrow", "streamlit")),
    "Dashboard dependencies unavailable",
)
class DashboardTest(unittest.TestCase):
    def test_replay_tabs_and_metrics_partition(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as temp:
            output = Path(temp) / "demo"
            self.assertEqual(main(["demo", "--out", str(output)]), 0)
            with patch.dict(os.environ, {"ENERGY_BUNDLE": str(output)}):
                app = AppTest.from_file(str(APP), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertEqual(
                    [tab.label for tab in app.tabs],
                    ["Recorded forecast", "Alert review", "Evaluation"],
                )
                app.date_input[0].set_value(app.date_input[0].min).run()
                app.radio[0].set_value("validation").run()
                self.assertFalse(app.exception)

    def test_missing_bundle_offers_recovery_command(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"ENERGY_BUNDLE": str(Path(temp) / "missing")}):
                app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn("replay bundle could not be opened", app.error[0].value)
        self.assertIn("energy_lab demo", app.code[0].value)
