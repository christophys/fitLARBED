# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Compiles the small C routines of the package once per computer (cache: ~/.cache/fitlarbed)."""
import ctypes
import functools
import hashlib
import os
import platform
import subprocess
import tempfile


@functools.lru_cache(None)
def load(name, *flags):
    """ctypes library of fitlarbed/<name>.c."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".c")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read() + (platform.node() + " ".join(flags)).encode()).hexdigest()[:12]
    d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "fitlarbed")
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
    except OSError:
        d = tempfile.mkdtemp(prefix="fitlarbed_")
    so = os.path.join(d, f"{name}_{tag}.so")
    if not os.path.exists(so):
        tmp = so + f".{os.getpid()}"
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", *flags, src,
                        "-o", tmp, "-lm"], check=True, capture_output=True)
        os.replace(tmp, so)
    return ctypes.CDLL(so)


def optional(name, *flags):
    """As load, but None without a C compiler."""
    try:
        return load(name, *flags)
    except (OSError, subprocess.CalledProcessError):
        return None
