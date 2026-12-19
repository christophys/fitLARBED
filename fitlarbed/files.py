# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Files that are read and replaced while the program runs.  Windows does not replace a file that is open anywhere."""
import os
import time

import numpy as np


def load_npz(path):
    """All arrays of an .npz file as a dict; the file is closed again (np.load alone keeps it open)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_text(path, text):
    """Text with Unix line ends on every system: bash and sbatch on the cluster do not accept those of Windows."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def replace(tmp, path, seconds=5.0):
    """os.replace; waits a little if another program (virus scanner, OneDrive, backup) holds the file."""
    t0, delay = time.time(), 0.05
    while True:
        try:
            return os.replace(tmp, path)
        except PermissionError as e:
            if time.time() - t0 > seconds:
                raise PermissionError(e.errno, f"{path} is in use by another program or write-protected; the new version "
                                               f"was kept as {tmp}") from e
            time.sleep(delay)
            delay = min(2 * delay, 0.5)
