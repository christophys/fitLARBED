# SPDX-License-Identifier: BSD-3-Clause
"""fitLARBED as a stand-alone web application:  solara run webapp/solara_app.py
Environment: FITLARBED_DATA (folder shown in tab 1), FITLARBED_WORK (results)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import solara  # noqa: E402

from fitlarbed.app import App  # noqa: E402


@solara.component
def Page():
    app = solara.use_memo(lambda: App(os.environ.get("FITLARBED_DATA"), os.environ.get("FITLARBED_WORK")), [])
    solara.Title("fitLARBED")
    solara.display(app.ui)
