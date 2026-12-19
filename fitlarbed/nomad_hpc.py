# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Moving LARBED jobs between NOMAD and a SLURM cluster, in chunks (from fit4DSTEM, ``fit4dstem.nomad_hpc``).

The dashboard stores the job (configuration, scripts, code) in a folder of the NOMAD project.  A short start script is
sent to the cluster -- directly from the dashboard (:mod:`fitlarbed.submit`) or with a command on the user's computer.
The cluster then pulls the job and the raw data from NOMAD through the REST API, submits the SLURM jobs and pushes the
results to the same project.

* download: ``GET /uploads/{id}/raw/{path}?offset=&length=`` in pieces of ``chunk_mb`` (resumable);
* upload: ``PUT /uploads/{id}/raw/{folder}?file_name=x.zip`` (zips of at most ``chunk_mb``; larger files as numbered
  parts with a manifest, joined again by :func:`fetch_folder`).

Standard library only and Python >= 3.6, so that it also runs with the system Python of a login node.  The token is
read from ``--token-file`` (default ``.nomad_token``) or the environment variable NOMAD_TOKEN; it is never printed.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

DEFAULT_CHUNK_MB = 32
MANIFEST = ".parts.json"


class TransferError(RuntimeError):
    pass


def _q(path):
    return urllib.parse.quote(str(path or "").strip("/"))


BUSY = ("blocked by another process", "currently being processed", "already running")
JOB_SCOPES = ["uploads:read", "uploads:write"]


def _no_scope(e):
    return "scope" in str(e).lower() and "(403)" in str(e)


def token_days_left(token):
    """Days until a token with a readable expiry (JWT) ends; None for other tokens, such as personal access tokens."""
    try:
        part = str(token).split(".")[1]
        exp = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))).get("exp")
        return None if exp is None else (float(exp) - time.time()) / 86400
    except (IndexError, ValueError, TypeError, AttributeError):
        return None


class Api:
    """NOMAD API v1 (urllib only) with retries: network errors, 5xx, 429 and "upload is being processed"."""

    def __init__(self, url, token, timeout=600, retries=6, log=None, opener=None, busy_wait=1800):
        self.url = str(url).rstrip("/")
        self.token = str(token or "").strip()
        self.timeout = timeout
        self.retries = retries
        self.busy_wait = busy_wait                            # s; how long to wait for another process of the upload
        self.log = log or (lambda m: None)
        self.opener = opener or urllib.request.urlopen

    def request(self, method, path, params=None, data=None, raw=False, ctype="application/octet-stream"):
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        hdr = {"Accept": "*/*" if raw else "application/json", "Authorization": "Bearer " + self.token}
        if data is not None:
            hdr["Content-Type"] = ctype
        delay, attempt, t0 = 5.0, -1, time.time()
        while True:
            attempt += 1
            req = urllib.request.Request(self.url + path + q, data=data, headers=hdr, method=method)
            try:
                with self.opener(req, timeout=self.timeout) as r:
                    body = r.read()
                return body if raw else json.loads(body.decode() or "{}")
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode(errors="replace")[:400]
                except Exception:  # noqa: BLE001
                    detail = ""
                if e.code in (400, 409) and any(b in detail.lower() for b in BUSY):
                    if time.time() - t0 < self.busy_wait:     # another process works on this upload: wait for it
                        self.log("NOMAD is still processing this upload, next attempt in %.0f s" % min(delay, 30))
                        time.sleep(min(delay, 30))
                        delay *= 2
                        continue
                elif (e.code >= 500 or e.code == 429) and attempt < self.retries:
                    self.log("NOMAD %s (%d: %s), retrying in %.0f s" % (method, e.code, detail[:120], delay))
                    time.sleep(delay)
                    delay = min(delay * 2, 300)
                    continue
                if e.code in (401, 403):
                    raise TransferError("NOMAD refused the request (%d): the token is invalid, expired or has no "
                                        "access to this upload. %s" % (e.code, detail))
                raise TransferError("NOMAD %s %s failed (%d): %s" % (method, path, e.code, detail))
            except (urllib.error.URLError, OSError) as e:
                if attempt < self.retries:
                    self.log("NOMAD not reachable (%s), retrying in %.0f s" % (getattr(e, "reason", e), delay))
                    time.sleep(delay)
                    delay = min(delay * 2, 300)
                    continue
                raise TransferError("NOMAD is not reachable (%s)" % (getattr(e, "reason", e),))
    # ------------------------------------------------------------------ reading
    def stat(self, upload_id, path):
        """Size of a file, or None if it does not exist / is a folder."""
        try:
            r = self.request("GET", "/uploads/%s/rawdir/%s" % (_q(upload_id), _q(path)))
        except TransferError as e:
            if "(404)" in str(e):
                return None
            raise
        fm = r.get("file_metadata") or {}
        return int(fm["size"]) if "size" in fm else None

    def listdir(self, upload_id, path=""):
        """[(name, is_file, size)] of a folder (all pages)."""
        out, page = [], 1
        while True:
            r = self.request("GET", "/uploads/%s/rawdir/%s" % (_q(upload_id), _q(path)),
                             {"page_size": 500, "page": page})
            dm = r.get("directory_metadata")
            if dm is None:
                break
            items = dm.get("content", [])
            out += [(e.get("name"), bool(e.get("is_file")), e.get("size")) for e in items]
            pag = r.get("pagination") or {}
            if len(items) < 500 or page * 500 >= int(pag.get("total", 0) or 0):
                break
            page += 1
        return out

    def walk(self, upload_id, folder):
        """[(path relative to folder, size)] of all files below folder."""
        out, todo = [], [""]
        while todo:
            sub = todo.pop()
            base = "/".join(s for s in (folder.strip("/"), sub) if s)
            for name, is_file, size in self.listdir(upload_id, base):
                rel = sub + "/" + name if sub else name
                if is_file:
                    out.append((rel, int(size or 0)))
                else:
                    todo.append(rel)
        return sorted(out)

    def read(self, upload_id, path, offset=None, length=None):
        p = {"decompress": "false", "ignore_mime_type": "true"}
        if offset is not None:
            p.update(offset=int(offset), length=int(length))
        return self.request("GET", "/uploads/%s/raw/%s" % (_q(upload_id), _q(path)), p, raw=True)

    def job_token(self, days=30, name="fitLARBED"):
        """A token for the cluster: (token, days it is valid or None if unknown, what it is).

        1. NOMAD >= 1.4.3: a new personal access token that may only read and write uploads,
        2. older versions: a new app token,
        3. if this token is not allowed to create others (it is a personal or app token itself): this token, if it
           lives long enough.  A browser login expires within minutes or hours and is of no use for a job."""
        wish = [d for d in sorted({float(days), 30.0, 14.0, 7.0, 1.0}, reverse=True) if d <= float(days)]
        errors = []
        for d in wish:
            body = {"metadata": {"name": str(name)[:60], "scopes": JOB_SCOPES,
                                 "description": "cluster job, made by the fitLARBED dashboard"},
                    "expires_in_days": max(1, int(d))}
            try:
                r = self.request("POST", "/auth/pats", data=json.dumps(body).encode(), ctype="application/json")
                if r.get("raw_token"):
                    return r["raw_token"], d, "personal access token (uploads only)"
            except TransferError as e:
                errors.append(str(e))
                if "(404)" in str(e) or "(405)" in str(e) or _no_scope(e):
                    break                                             # not available, or not allowed at all
        for d in wish:
            try:
                r = self.request("GET", "/auth/app_token", {"expires_in": int(d * 86400)})
                if r.get("app_token"):
                    return r["app_token"], d, "app token"
            except TransferError as e:
                errors.append(str(e))
                if _no_scope(e):
                    break
        if any(_no_scope(e) for e in errors):
            left = token_days_left(self.token)
            if left is None or left > 0.5:
                return self.token, left, "the token entered in tab 1"
            raise TransferError(
                "the token in use is valid for only %.1f more hours and may not create another one. Make a personal "
                "access token in NOMAD (profile menu > Settings > Tokens, scopes uploads:read and uploads:write) and "
                "enter it in tab 4, 'token for the cluster'" % (24 * max(left, 0)))
        raise TransferError("NOMAD did not issue a token for the job (%s). Make a personal access token in NOMAD "
                            "(profile menu > Settings > Tokens, scopes uploads:read and uploads:write) and enter it in "
                            "tab 4, 'token for the cluster'" % (errors[-1] if errors else "no answer"))

    # ------------------------------------------------------------------ writing
    def put(self, upload_id, folder, name, data):
        """One request: a zip is extracted into folder by NOMAD, any other file is stored as it is.

        NOMAD answers at once and stores the file in a background process; this waits until it is done (the option
        wait_for_processing of NOMAD is of no use here: it is refused for zip files)."""
        r = self.request("PUT", "/uploads/%s/raw/%s" % (_q(upload_id), _q(folder)), {"file_name": name}, data=data)
        self.wait(upload_id)
        return r

    def wait(self, upload_id):
        """Wait until NOMAD has finished processing the upload; an error if that failed."""
        t0, delay = time.time(), 0.5
        while True:
            d = self.request("GET", "/uploads/%s" % _q(upload_id)).get("data") or {}
            if not d.get("process_running"):
                break
            if time.time() - t0 > self.busy_wait:
                raise TransferError("NOMAD is still processing the upload after %.0f min (%s)" % (
                    self.busy_wait / 60, d.get("last_status_message") or d.get("current_process") or ""))
            time.sleep(delay)
            delay = min(delay * 1.5, 10)
        if str(d.get("process_status", "")).upper() == "FAILURE":
            raise TransferError("NOMAD could not process the files: " + "; ".join(map(str, d.get("errors") or [
                d.get("last_status_message") or "no reason given"]))[:400])


# ---------------------------------------------------------------------------------------------- download
def download(api, upload_id, path, dest, chunk_mb=DEFAULT_CHUNK_MB, size=None, progress=None, fresh=False):
    """One raw file in chunks to ``dest``; resumable (``dest.partial``); skipped if ``dest`` is complete (has the right
    size), unless fresh."""
    size = api.stat(upload_id, path) if size is None else size
    if size is None:
        raise TransferError("%s is not a file of upload %s" % (path, upload_id))
    if os.path.isfile(dest) and os.path.getsize(dest) == size and not fresh:
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".partial"
    done = os.path.getsize(part) if os.path.isfile(part) and not fresh else 0
    if done > size:
        done = 0
    step = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    t0 = time.time()
    with open(part, "r+b" if done else "wb") as f:
        f.seek(done)
        f.truncate()
        while done < size:
            n = min(step, size - done)
            b = api.read(upload_id, path, done, n)
            if len(b) != n:
                raise TransferError("%s: got %d of %d bytes at offset %d" % (path, len(b), n, done))
            f.write(b)
            f.flush()
            done += n
            if progress:
                progress(path, done, size, time.time() - t0)
    os.replace(part, dest)
    return dest


def fetch_folder(api, upload_id, folder, dest, chunk_mb=DEFAULT_CHUNK_MB, progress=None, skip=()):
    """All files of a NOMAD folder into ``dest`` (parts joined again).  Returns the local paths.  Files up to 4 MB
    (settings, scripts, code) are always fetched: they may have changed without a change of their size."""
    files = [(rel, size) for rel, size in api.walk(upload_id, folder)
             if not any(rel == s or rel.startswith(s.rstrip("/") + "/") for s in skip)]
    got, done_parts = [], set()
    for rel, size in files:                    # manifests first: parts of files already joined are not fetched
        if rel.endswith(MANIFEST):
            local = os.path.join(dest, *rel.split("/"))
            download(api, upload_id, folder.strip("/") + "/" + rel, local, chunk_mb, size, progress)
            got.append(local)
            with open(local) as f:
                man = json.load(f)
            target = os.path.join(os.path.dirname(local), man["name"])
            if os.path.isfile(target) and os.path.getsize(target) == man["size"]:
                sub = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
                done_parts.update(sub + p for p in man["parts"])
    for rel, size in files:
        if rel.endswith(MANIFEST) or rel in done_parts:
            continue
        local = os.path.join(dest, *rel.split("/"))
        download(api, upload_id, folder.strip("/") + "/" + rel, local, chunk_mb, size, progress, (size or 0) <= 4 << 20)
        got.append(local)
    for m in [g for g in got if g.endswith(MANIFEST)]:
        join_parts(m)
    return got


def join_parts(manifest):
    """Join the parts listed in ``name.parts.json`` into ``name`` (checks size and sha256), then remove them."""
    with open(manifest) as f:
        man = json.load(f)
    d = os.path.dirname(manifest)
    target = os.path.join(d, man["name"])
    if not (os.path.isfile(target) and os.path.getsize(target) == man["size"]):
        h = hashlib.sha256()
        with open(target + ".joining", "wb") as fo:
            for p in man["parts"]:
                with open(os.path.join(d, p), "rb") as fi:
                    while True:
                        b = fi.read(1 << 22)
                        if not b:
                            break
                        h.update(b)
                        fo.write(b)
        if os.path.getsize(target + ".joining") != man["size"] or h.hexdigest() != man["sha256"]:
            raise TransferError("joining %s failed: size or checksum differ" % man["name"])
        os.replace(target + ".joining", target)
    for p in man["parts"]:
        if os.path.isfile(os.path.join(d, p)):
            os.remove(os.path.join(d, p))
    return target


# ---------------------------------------------------------------------------------------------- upload
def push(api, upload_id, items, folder, chunk_mb=DEFAULT_CHUNK_MB, progress=None, log=None):
    """Files ``items`` = [(local path, name in folder)] into ``folder`` of the upload, in requests of at most
    ``chunk_mb``: small files are grouped into zips, a larger file is sent as raw parts with a manifest.
    Returns the number of requests."""
    log = log or (lambda m: None)
    limit = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    items = [(p, a.replace(os.sep, "/").strip("/")) for p, a in items if os.path.isfile(p)]
    for _p, a in items:
        if ".." in a.split("/"):
            raise TransferError("invalid name " + a)
    total = sum(os.path.getsize(p) for p, _a in items) or 1
    sent = [0]
    n_req = [0]

    def send(name, data, sub=""):
        f = "/".join(s for s in (folder.strip("/"), sub) if s)
        api.put(upload_id, f, name, data)
        n_req[0] += 1

    batch, bsize = [], 0

    def flush():
        if not batch:
            return
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for p, a in batch:
                z.write(p, a)
        send("fitlarbed_%d_%d.zip" % (os.getpid(), int(time.time() * 1000)), buf.getvalue())
        for p, _a in batch:
            sent[0] += os.path.getsize(p)
        if progress:
            progress(sent[0], total)
        del batch[:]

    for p, a in items:
        s = os.path.getsize(p)
        if s + 512 > limit:                                   # a large file: raw parts + manifest
            flush()
            sub, name = (a.rsplit("/", 1) if "/" in a else ("", a))
            h = hashlib.sha256()
            parts = []
            with open(p, "rb") as fi:
                k = 0
                while True:
                    b = fi.read(limit)
                    if not b:
                        break
                    h.update(b)
                    pn = "%s.part%04d" % (name, k)
                    send(pn, b, sub)
                    parts.append(pn)
                    sent[0] += len(b)
                    if progress:
                        progress(sent[0], total)
                    k += 1
            man = json.dumps({"name": name, "size": s, "sha256": h.hexdigest(), "parts": parts}).encode()
            send(name + MANIFEST, man, sub)
            log("%s sent in %d parts" % (a, len(parts)))
            continue
        if bsize + s + 512 > limit:
            flush()
            bsize = 0
        batch.append((p, a))
        bsize += s + 512
    flush()
    return n_req[0]


# ---------------------------------------------------------------------------------------------- start script
BOOTSTRAP = r"""#!/bin/bash
# fitlarbed job "{job}": start script generated by the dashboard ({date}).  Pulls the job and the data from NOMAD,
# sets up the Python environment once and submits the SLURM jobs.  Running it again resumes: finished downloads and
# finished fits are skipped.
set -euo pipefail
rm -f -- "$0"                                 # this file contains the access token
API='{api}'
UPLOAD='{upload}'
FOLDER='{folder}'
CHUNK_MB={chunk_mb}
BASE="{base}"
JOBDIR="$BASE/{job}"
mkdir -p "$JOBDIR/data" "$BASE/_data"
cd "$JOBDIR"
( umask 077; printf '%s\n' '{token}' > .nomad_token )
set +u
{modules}
set -u
PY=$(command -v python3)
echo "fitlarbed: job folder $JOBDIR ($($PY --version 2>&1))"
"$PY" - "$API" "$UPLOAD" "$FOLDER/nomad_hpc.py" <<'PYEOF'
import sys, urllib.request, urllib.parse
api, up, path = sys.argv[1:4]
tok = open(".nomad_token").read().strip()
url = api.rstrip("/") + "/uploads/" + urllib.parse.quote(up) + "/raw/" + urllib.parse.quote(path)
req = urllib.request.Request(url, headers={{"Authorization": "Bearer " + tok}})
open("nomad_hpc.py", "wb").write(urllib.request.urlopen(req, timeout=600).read())
PYEOF
"$PY" nomad_hpc.py fetch-job --api "$API" --upload "$UPLOAD" --folder "$FOLDER" --dest . --chunk-mb "$CHUNK_MB"
if "$PY" nomad_hpc.py finished; then
  rm -f intensities.npz                       # was fetched again a moment ago
  echo "fitlarbed: this job is finished, its results are in NOMAD ($FOLDER/results) and its data here were deleted."
  echo "  To repeat it, use another job name, or delete $JOBDIR/cleaned.json and submit again."
  exit 0
fi
"$PY" nomad_hpc.py fetch-data --api "$API" --upload "$UPLOAD" --dest "$BASE/_data" --chunk-mb "$CHUNK_MB"
VENV="{venv}"
good() {{ "$1" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; }}
if [ -e "$VENV/bin/python" ] && ! good "$VENV/bin/python"; then
  OLD="$VENV.old.$(date +%Y%m%d%H%M%S)"
  echo "fitlarbed: the Python environment is too old ($("$VENV/bin/python" --version 2>&1)); moved to $OLD"
  mv "$VENV" "$OLD"
fi
if [ ! -x "$VENV/bin/python" ]; then
  NEW=""
  for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null && good "$c" && "$c" -c 'import venv, ensurepip' 2>/dev/null; then
      NEW=$(command -v "$c"); break
    fi
  done
  if [ -z "$NEW" ]; then                      # the system is too old: a Python of its own in the home folder
    echo "fitlarbed: $($PY --version 2>&1) is too old, installing Python 3.12 in $BASE/_python"
    "$PY" - "$BASE/_python" <<'PYEOF' || true
import hashlib, io, json, os, platform, sys, urllib.request, zipfile
dest, m = sys.argv[1], platform.machine()
try:
    d = json.loads(urllib.request.urlopen("https://pypi.org/pypi/uv/json", timeout=60).read().decode())
    f = [u for u in d["urls"] if u["filename"].endswith(".whl") and "linux" in u["filename"] and m in u["filename"]]
    f.sort(key=lambda u: "musllinux_1_1" not in u["filename"])          # static: runs with every C library
    b = urllib.request.urlopen(f[0]["url"], timeout=600).read()
    if hashlib.sha256(b).hexdigest() != f[0]["digests"]["sha256"]:
        raise ValueError("wrong checksum")
    z = zipfile.ZipFile(io.BytesIO(b))
    if not os.path.isdir(dest):
        os.makedirs(dest)
    uv = os.path.join(dest, "uv")
    with open(uv, "wb") as h:
        h.write(z.read([n for n in z.namelist() if n.endswith("/scripts/uv")][0]))
    os.chmod(uv, 0o755)
except Exception as e:
    print("fitlarbed: download from pypi.org failed: %s" % e)
PYEOF
    export UV_PYTHON_INSTALL_DIR="$BASE/_python" UV_CACHE_DIR="$BASE/_python/cache" UV_PYTHON_PREFERENCE=only-managed
    if [ -x "$BASE/_python/uv" ] && "$BASE/_python/uv" python install --no-bin 3.12; then
      NEW=$("$BASE/_python/uv" python find 3.12)
      rm -rf -- "$BASE/_python/cache"
    fi
  fi
  if [ -z "$NEW" ] || ! good "$NEW"; then
    echo "fitlarbed: no Python 3.10 to 3.13 found, and it could not be installed. Enter a module that provides it in tab 4"
    echo "  (field 'modules') and store and submit the job again. Modules of this cluster:"
    (module avail -t 2>&1 || true) | grep -i -E 'python|conda' | head -20 || true
    exit 1
  fi
  echo "fitlarbed: making the Python environment $VENV with $("$NEW" --version 2>&1)"
  "$NEW" -m venv "$VENV"
fi
set +u; source "$VENV/bin/activate"; set -u
if ! python -c "import numpy, scipy, h5py, matplotlib, torch" 2>/dev/null; then
  echo "fitlarbed: installing numpy, scipy, h5py, matplotlib and torch (several GB, takes a few minutes)"
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet --no-cache-dir numpy scipy h5py matplotlib {torch}
fi
sed -i 's/\r$//' ./*.sh ./*.slurm              # line ends of Windows
chmod +x submit.sh
./submit.sh
echo "fitlarbed: submitted; results go to NOMAD upload $UPLOAD, folder $FOLDER/results"
"""


def bootstrap_script(job, api, upload, folder, token, modules="", venv="~/venvs/fitlarbed",
                     base="$HOME/fitlarbed_jobs", chunk_mb=DEFAULT_CHUNK_MB, torch="torch"):
    for v in (job, api, upload, folder, token):
        if "'" in str(v) or "\n" in str(v):
            raise ValueError("quotes and line breaks are not allowed in job names, paths and tokens")
    for v in (job, modules, venv, base, torch):
        if any(c in str(v) for c in "`;|&<>\n\"\\") or "$(" in str(v):
            raise ValueError("special characters are not allowed in job name, modules and paths")
    if not job.replace("-", "").replace("_", "").isalnum():
        raise ValueError("job name: only letters, digits, - and _")
    mods = ("module load " + modules.strip()) if modules.strip() else "# (no modules)"
    venv = venv.replace("~/", "$HOME/", 1) if venv.startswith("~/") else venv
    return BOOTSTRAP.format(job=job, date=time.strftime("%Y-%m-%d %H:%M"), api=api.rstrip("/"), upload=upload,
                            folder=folder.strip("/"), chunk_mb="%g" % float(chunk_mb), base=base, token=token,
                            modules=mods, venv=venv, torch=torch)


def start_command(script, host="hpc", job="job"):
    """The command for the user's computer (PowerShell, cmd, bash, zsh): sends the start script through ssh on
    stdin (base64, so no quoting problems; the token never appears on a command line of the cluster)."""
    b64 = base64.b64encode(script.encode()).decode()
    return 'echo %s | ssh %s "%s"' % (b64, host, remote_command(job))


def remote_command(job):
    """Shell command on the cluster that reads the base64 start script from stdin and runs it."""
    name = "start_%s.sh" % "".join(c if c.isalnum() or c in "-_" else "_" for c in job)
    return ("umask 077; mkdir -p ~/fitlarbed_jobs; base64 -di > ~/fitlarbed_jobs/%s && bash ~/fitlarbed_jobs/%s"
            % (name, name))


def fetch_data(api, default_upload, config, dest, chunk_mb=DEFAULT_CHUNK_MB, progress=None):
    """Raw data files of the job (config["data"]["files"]: [{upload_id, path}]) into dest/<upload>/<path>; they are
    shared by all jobs.  data/<n>_<name> links to them."""
    out = []
    os.makedirs("data", exist_ok=True)
    for n, f in enumerate((config.get("data") or {}).get("files") or []):
        up, path = f.get("upload_id") or default_upload, f["path"].strip("/")
        if ".." in (up + "/" + path).split("/"):
            raise TransferError("invalid path " + path)
        local = os.path.join(dest, up, *path.split("/"))
        download(api, up, path, local, chunk_mb, progress=progress)
        link = os.path.join("data", "%03d_%s" % (n, os.path.basename(path)))
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(local), link)
        out.append(link)
    return out


# ---------------------------------------------------------------------------------------------- free space on the cluster
CLEANED = "cleaned.json"


def run_name(c, k):
    r = c["runs"][k]
    return "%02d_%s_s%s" % (k, r.get("label") or r.get("start", c["fit"].get("start", "")), r.get("seed", 0))


def _settings(c):
    """Checksum of everything in the configuration that changes the results."""
    d = {k: v for k, v in c.items() if k not in ("slurm", "nomad", "cleanup") and not k.startswith("_")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def finished(job_dir="."):
    """True if this job, with the same settings, was finished and its data were deleted here."""
    try:
        with open(os.path.join(job_dir, CLEANED)) as f, open(os.path.join(job_dir, "config.json")) as g:
            return json.load(f)["settings"] == _settings(json.load(g))
    except (OSError, ValueError, KeyError):
        return False


def same_in_nomad(api, upload_id, path, local, chunk_mb=DEFAULT_CHUNK_MB):
    """Reads the file back from NOMAD (or its parts) and compares it with the local one, byte by byte."""
    step = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    size = api.stat(upload_id, path)
    if size is not None:
        pieces = [(path, size)]
    else:
        if api.stat(upload_id, path + MANIFEST) is None:
            return False
        man = json.loads(api.read(upload_id, path + MANIFEST).decode())
        base = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
        pieces = [(base + p, api.stat(upload_id, base + p)) for p in man["parts"]]
    if any(s is None for _p, s in pieces) or sum(s for _p, s in pieces) != os.path.getsize(local):
        return False
    with open(local, "rb") as f:
        for p, s in pieces:
            at = 0
            while at < s:
                n = min(step, s - at)
                if api.read(upload_id, p, at, n) != f.read(n):
                    return False
                at += n
    return True


def clean(job_dir, log=print, api=None, queue=False):
    """Delete input data and results of a finished job here, after every result was read back from NOMAD and found equal.
    Settings, scripts, code and logs stay.  Nothing is deleted if a fit is missing or a result differs.  Raw data that
    another job has not extracted yet are kept.  Returns the number of bytes freed, None if everything was kept."""
    job_dir = os.path.realpath(job_dir)
    j = lambda *a: os.path.join(job_dir, *a)
    with open(j("config.json")) as f:
        c = json.load(f)
    nm = c.get("nomad")

    def keep(why):
        log("nothing was deleted: " + why)
        return None
    if not nm:
        return keep("the job has no NOMAD project")
    if finished(job_dir) and not os.path.isdir(j("runs")):
        log("the data of this job were deleted before")
        return 0
    if queue and os.path.isfile(j("jobs.txt")):
        with open(j("jobs.txt")) as f:
            ids = ",".join(f.read().split())
        if ids:
            p = subprocess.Popen(["squeue", "-h", "-j", ids], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if p.communicate()[0].strip():
                return keep("jobs of this folder are still in the queue")
    names = [run_name(c, k) for k in range(len(c["runs"]))]
    miss = [n for n in names if not os.path.isfile(j("runs", n, "done"))]
    if miss:
        return keep("%d of %d fits are not finished (%s)" % (len(miss), len(names), ", ".join(miss[:4])))
    if not os.path.isfile(j("report", "summary.json")):
        return keep("the report is missing")
    if api is None:
        try:
            with open(j(".nomad_token")) as f:
                api = Api(nm["api"], f.read().strip(), log=log, retries=3)
        except OSError:
            return keep("the NOMAD token of the job is missing; store and submit the job again")
    up, top, mb = nm["upload_id"], nm["folder"].strip("/"), nm.get("chunk_mb", DEFAULT_CHUNK_MB)
    # ---- 1. every result has to be in NOMAD
    res = [(j("runs", n, f), top + "/results/runs/" + n) for n in names for f in ("fit.npz", "status.json")]
    res += [(j("report", f), top + "/results") for f in sorted(os.listdir(j("report")))]
    if os.path.isfile(j("intensities.npz")):
        res.append((j("intensities.npz"), top if c.get("intensities") else top + "/results"))
    try:
        for p, folder in res:
            if not os.path.isfile(p):
                return keep("%s is missing here" % os.path.relpath(p, job_dir))
            name = os.path.basename(p)
            if not same_in_nomad(api, up, folder + "/" + name, p, mb):
                log("%s is not (or not completely) in NOMAD, sending it again" % os.path.relpath(p, job_dir))
                push(api, up, [(p, name)], folder, mb)
                if not same_in_nomad(api, up, folder + "/" + name, p, mb):
                    return keep("%s in NOMAD differs from the one here" % os.path.relpath(p, job_dir))
        log("all %d result files were read back from NOMAD and are identical" % len(res))
        # ---- 2. raw data: still in NOMAD, and not needed by another job
        base, raw = os.path.dirname(job_dir), []
        store = os.path.realpath(os.path.join(base, "_data"))
        want = {}
        for o in sorted(os.listdir(base)):
            q = os.path.join(base, o)
            if os.path.realpath(q) == job_dir or not os.path.isfile(os.path.join(q, "config.json")):
                continue
            if os.path.isfile(os.path.join(q, "intensities.npz")) or finished(q):
                continue
            try:
                with open(os.path.join(q, "config.json")) as f:
                    d = json.load(f)
                for x in (d.get("data") or {}).get("files") or []:
                    want[(x.get("upload_id") or (d.get("nomad") or {}).get("upload_id"), x["path"].strip("/"))] = o
            except (OSError, ValueError, KeyError):
                return keep("the settings of the job %s cannot be read; it may need the same data" % o)
        kept = {}
        for x in (c.get("data") or {}).get("files") or []:
            u, path = x.get("upload_id") or up, x["path"].strip("/")
            p = os.path.realpath(os.path.join(store, u, *path.split("/")))
            if not p.startswith(store + os.sep) or not os.path.isfile(p):
                continue
            if (u, path) in want:
                kept.setdefault(want[(u, path)], []).append(p)
            elif api.stat(u, path) != os.path.getsize(p):
                kept.setdefault("", []).append(p)
            else:
                raw.append(p)
    except (TransferError, ValueError, KeyError) as e:
        return keep("the results could not be checked in NOMAD (%s)" % e)
    for o, v in sorted(kept.items()):
        log("%d raw data file(s) kept: " % len(v) + ("the job %s has not extracted them yet" % o if o else
                                                     "not found in NOMAD with the same size"))
    # ---- 3. delete
    free = [0]

    def drop(p):
        if os.path.islink(p):
            os.remove(p)
        elif os.path.isfile(p):
            n = os.path.getsize(p)
            os.remove(p)
            free[0] += n
    with open(j(CLEANED), "w") as f:
        json.dump(dict(settings=_settings(c), time=time.strftime("%Y-%m-%d %H:%M:%S"), results=top + "/results",
                       upload_id=up), f, indent=1)
    for d in ("runs", "report", "swarm", "unsent"):
        for root, dirs, files in os.walk(j(d), topdown=False):
            for n in files + [q for q in dirs if os.path.islink(os.path.join(root, q))]:
                drop(os.path.join(root, n))
            try:
                os.rmdir(root)
            except OSError:
                pass
    if os.path.isdir(j("data")):
        for n in os.listdir(j("data")):
            if os.path.islink(j("data", n)):                                     # never files that somebody put there
                os.remove(j("data", n))
    for n in os.listdir(job_dir):
        if n == "intensities.npz" or n.startswith("film.npz") or n.endswith((".partial", ".part.npz")):
            drop(j(n))
    for p in raw:
        drop(p)
        drop(p + ".partial")
        d = os.path.dirname(p)
        while d.startswith(store + os.sep) and not os.listdir(d):
            os.rmdir(d)
            d = os.path.dirname(d)
    log("deleted here: %d result and %d raw data files, %.2f GB freed; the results are in NOMAD, %s/results" % (
        len(res), len(raw), free[0] / 1e9, top))
    return free[0]


# ---------------------------------------------------------------------------------------------- CLI
def _token(args):
    if os.environ.get("NOMAD_TOKEN"):
        return os.environ["NOMAD_TOKEN"].strip()
    with open(args.token_file) as f:
        return f.read().strip()


def _progress():
    last = [0.0]

    def p(path, done, size, dt):
        now = time.time()
        if done == size or now - last[0] > 10:
            last[0] = now
            print("  %s: %.0f %% (%.0f of %.0f MB, %.1f MB/s)" % (path, 100.0 * done / max(size, 1), done / 1e6,
                                                                size / 1e6, done / 1e6 / max(dt, 1e-3)), flush=True)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["clean"]:                                 # clean <job folder>
        clean(argv[1] if len(argv) > 1 else ".", queue=True)
        return 0
    if argv[:1] == ["finished"]:
        return 0 if finished(argv[1] if len(argv) > 1 else ".") else 1
    ap = argparse.ArgumentParser(prog="nomad_hpc.py", description="chunked transfers between NOMAD and a cluster")
    ap.add_argument("command", choices=["fetch-job", "fetch-data", "fetch", "push"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--api", required=True)
    ap.add_argument("--upload", required=True)
    ap.add_argument("--folder", default="")
    ap.add_argument("--path", default="")
    ap.add_argument("--dest", default=".")
    ap.add_argument("--chunk-mb", type=float, default=DEFAULT_CHUNK_MB)
    ap.add_argument("--token-file", default=".nomad_token")
    a = ap.parse_args(argv)
    api = Api(a.api, _token(a), log=lambda m: print(m, flush=True))
    if a.command == "fetch-job":
        got = fetch_folder(api, a.upload, a.folder, a.dest, a.chunk_mb, _progress(), skip=("results",))
        print("fetched %d file(s) of %s" % (len(got), a.folder))
    elif a.command == "fetch-data":
        with open("config.json") as f:
            got = fetch_data(api, a.upload, json.load(f), a.dest, a.chunk_mb, _progress())
        print("data ready: %d file(s)" % len(got))
    elif a.command == "fetch":
        download(api, a.upload, a.path, a.dest, a.chunk_mb, progress=_progress())
        print("data set ready: %s (%.2f GB)" % (a.dest, os.path.getsize(a.dest) / 1e9))
    else:
        n = push(api, a.upload, [(f, os.path.basename(f)) for f in a.files], a.folder, a.chunk_mb)
        print("pushed %d file(s) in %d request(s)" % (len(a.files), n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
