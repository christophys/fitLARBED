# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Submitting jobs from the dashboard: the SSH session of the HPC block shared by the dashboards
(:mod:`emingest.hpc_ssh`), with the job folder of fitLARBED."""
from __future__ import annotations

from emingest.hpc_ssh import Cluster as _Cluster
from emingest.hpc_ssh import SubmitError, UnknownHost, fingerprint, has_ssh, install_ssh, parse_address

from . import nomad_hpc


class Cluster(_Cluster):
    jobs_dir = "~/fitlarbed_jobs"
    clean_module = nomad_hpc


__all__ = ["Cluster", "SubmitError", "UnknownHost", "parse_address", "fingerprint", "has_ssh", "install_ssh",
           "nomad_hpc"]
