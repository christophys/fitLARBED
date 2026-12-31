# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Parameter sets of the dashboard: all settings of tabs 1 - 5, saved for later work, like the metadata templates of
EMingest.

* on the server, per NOMAD user (``<dir>/<user id>/<name>.yaml``) or for all users (``<dir>/_shared/``), where
  ``<dir>`` is ``FITLARBED_SETTINGS_DIR``, by default ``.volumes/fs/fitlarbed/parameter-sets`` next to the NOMAD files
  when running in NOMAD (persistent), else ``~/.local/share/fitlarbed/parameter-sets``;
* as a file to download and load again (:func:`dump` / :func:`parse`).

A file is YAML::

    fitlarbed_parameters: {version: 1, name: ..., saved: <ISO time>, saved_by: ..., saved_by_id: ..., program: ...}
    settings: {m_gmax: 1.2, m_start: triplet_first, ...}

Never stored: tokens, passwords, keys, the NOMAD address and project (see :data:`SKIP`)."""
from __future__ import annotations

import datetime as dt
import os
import re

import yaml

KEY = "fitlarbed_parameters"
SHARED = "_shared"
SKIP = ("token", "pass", "secret", "key", "w_url", "w_upload", "w_stored", "w_cif", "h_cmd", "h_acc", "h_user", "h_mail")


def settings_dir() -> str:
    env = os.environ.get("FITLARBED_SETTINGS_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    try:
        from nomad.config import config
        base = os.path.dirname(config.fs.staging.rstrip("/"))
        if base:
            return os.path.abspath(os.path.join(base, "fitlarbed", "parameter-sets"))
    except Exception:  # noqa: BLE001, S110 - not running in NOMAD
        pass
    return os.path.expanduser("~/.local/share/fitlarbed/parameter-sets")


def _user_folder(user_id) -> str:
    uid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(user_id or "local"))
    return uid if uid != SHARED else "_" + uid


def slug(name: str) -> str:
    s = re.sub(r"[^\w.-]+", "_", (name or "").strip(), flags=re.UNICODE).strip("._")
    return s[:80] or "parameters"


def allowed(name: str) -> bool:
    n = name.lower()
    return not any(k in n for k in SKIP)


def clean(settings: dict) -> dict:
    """Only simple values (text, numbers, yes/no, lists of numbers) of allowed names."""
    out = {}
    for k, v in (settings or {}).items():
        if not allowed(k):
            continue
        if isinstance(v, (tuple, list)):
            v = list(v)
            if not all(isinstance(x, (int, float, str, bool)) for x in v):
                continue
        elif not isinstance(v, (int, float, str, bool)) and v is not None:
            continue
        out[k] = v
    return out


def dump(settings: dict, name: str, user_name: str = "", user_id: str = "", program: str = "") -> str:
    head = {"version": 1, "name": name, "saved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if user_name:
        head["saved_by"] = user_name
    if user_id:
        head["saved_by_id"] = str(user_id)
    if program:
        head["program"] = program
    return yaml.safe_dump({KEY: head, "settings": clean(settings)}, sort_keys=False, allow_unicode=True)


def parse(text) -> tuple[dict, dict]:
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    d = yaml.safe_load(text) or {}
    if not isinstance(d, dict) or KEY not in d:
        raise ValueError("not a fitLARBED parameter file")
    return clean(d.get("settings") or {}), dict(d[KEY] or {})


def save(settings: dict, name: str, user_id, user_name: str = "", shared: bool = False, root: str | None = None,
         program: str = "") -> str:
    folder = os.path.join(root or settings_dir(), SHARED if shared else _user_folder(user_id))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, slug(name) + ".yaml")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(dump(settings, name, user_name, user_id, program))
    os.replace(tmp, path)
    return path


def listing(user_id, root: str | None = None) -> list[dict]:
    """Sets of the user and the shared ones: dict(name, path, shared, saved, saved_by, own)."""
    root = root or settings_dir()
    out = []
    for shared, folder in ((False, _user_folder(user_id)), (True, SHARED)):
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".yaml"):
                continue
            path = os.path.join(d, fn)
            try:
                with open(path, encoding="utf-8") as f:
                    head = (yaml.safe_load(f) or {}).get(KEY) or {}
            except Exception:  # noqa: BLE001, S112 - unreadable files are not listed
                continue
            out.append({"name": str(head.get("name") or fn[:-5]), "path": path, "shared": shared,
                        "saved": str(head.get("saved") or ""), "saved_by": str(head.get("saved_by") or ""),
                        "own": (not shared) or str(head.get("saved_by_id") or "") == str(user_id or "")})
    return sorted(out, key=lambda t: (t["shared"], t["name"].lower()))


def load(path: str) -> tuple[dict, dict]:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())


def delete(path: str, user_id, root: str | None = None) -> None:
    """Delete a set of the user, or a shared one the user saved."""
    root = os.path.abspath(root or settings_dir())
    path = os.path.abspath(path)
    if os.path.dirname(os.path.dirname(path)) != root:
        raise ValueError("not a parameter set")
    folder = os.path.basename(os.path.dirname(path))
    if folder == SHARED:
        _s, head = load(path)
        if str(head.get("saved_by_id") or "") != str(user_id or ""):
            raise PermissionError("only the user who saved a shared parameter set can delete it")
    elif folder != _user_folder(user_id):
        raise PermissionError("not your parameter set")
    os.remove(path)
