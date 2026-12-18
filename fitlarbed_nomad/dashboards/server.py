# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""FastAPI app of the dashboard that NOMAD mounts at ``{api_base_path}/dashboards/fitlarbed``.

The Solara server of the fitlarbed app (:mod:`.page`) runs as a child process of the NOMAD app
(:mod:`.solara_proxy`); this app forwards the pages, assets and websockets to it.  Several Solara
dashboards (e.g. fitLARBED and fit4DSTEM) can so be installed in the same NOMAD.

The sessions live in the child process of the NOMAD app process that started it: run the NOMAD app with one
worker process or sticky sessions, or serve the app separately (FITLARBED_DASHBOARD_URL).
"""
PAGE = "fitlarbed_nomad.dashboards.page:Page"


def create_app():
    from fastapi.responses import JSONResponse

    from .solara_proxy import SolaraProcess, proxy_app

    child = SolaraProcess(PAGE, name="fitlarbed").start()

    def healthz():
        import fitlarbed

        return JSONResponse({"status": "ok" if child.ready(0) else "starting",
                             "fitlarbed": getattr(fitlarbed, "__version__", "")})

    return proxy_app(child, title="fitlarbed dashboard", extra_routes={"/healthz": healthz})
