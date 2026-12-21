# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""NOMAD dashboard of fitLARBED, served at ``{api_base_path}/dashboards/fitlarbed/`` with the user's NOMAD login.

Environment variables of the NOMAD app process:

* ``FITLARBED_DASHBOARD_URL``  serve the app elsewhere and only link it from NOMAD
* ``FITLARBED_NOMAD_API``      API URL the app uses (default: this NOMAD)
* ``FITLARBED_NOMAD_PUBLIC_API`` API URL of this NOMAD for the cluster, if the address seen by the browser is not
  the right one (default: that address; the app itself may use an internal one)
* ``FITLARBED_SSH_HOST``       login node suggested in tab 4
* ``FITLARBED_SSH_ALLOWED``    comma-separated hosts the dashboard may connect to (recommended; empty: any)
* ``FITLARBED_SSH_HOSTKEYS``   confirmed host keys, "host:22=SHA256:...", comma-separated
"""
import os

from nomad.config.models.plugins import DashboardEntryPoint


class FitLARBEDDashboardEntryPoint(DashboardEntryPoint):
    def load(self):
        from .server import create_app

        return create_app()


fitlarbed_dashboard = FitLARBEDDashboardEntryPoint(
    name="LARBED structure factors",
    description="User manual (PDF): https://github.com/christophys/fitLARBED/blob/main/docs/fitLARBED_User_Manual.pdf — "
                "Background-subtracted intensities from rocking-beam electron diffraction (LARBED) and refinement of "
                "structure factors with strong and weak beams, here or on a GPU cluster.",
    id_url_safe="fitlarbed",
    launch_modes=["embedded", "tab"],
    external_url=os.environ.get("FITLARBED_DASHBOARD_URL") or None,
)
