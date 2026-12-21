# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Job folders for a SLURM GPU cluster: extraction of the intensities, then one fit per GPU (SLURM job array).

config.json holds everything (crystal, data files in NOMAD, extraction, model, fit, the list of runs, SLURM, NOMAD):

    python -m fitlarbed.job extract config.json          raw data -> intensities.npz, pushed to NOMAD
    python -m fitlarbed.job fit config.json --run K      one start (K from SLURM_ARRAY_TASK_ID); resumes
    python -m fitlarbed.job report config.json           comparison of all runs, figure, pushed to NOMAD
    python -m fitlarbed.job push config.json             push results that could not be sent from a compute node
    python -m fitlarbed.job clean config.json            delete data and results here once NOMAD has them
    python -m fitlarbed.job local config.json            everything in this process (tests, small jobs)

All runs differ in start values (known structure, kinematic magnitudes with random phases, ...) and seeds; the report
ranks them by misfit, which needs no reference structure.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import time
from dataclasses import asdict

import numpy as np

from . import crystal as cr
from .files import load_npz, replace, write_text
from .nomad_hpc import run_name

SLURM_DEFAULTS = dict(partition="gpu_a100", account="", gres="gpu:1", cpus=8, mem="32G", time_fit="04:00:00",
                      time_extract="02:00:00", partition_extract="", max_parallel=4, modules="", email="",
                      venv="~/venvs/fitlarbed", torch="torch")

HEAD = """#!/bin/bash
#SBATCH --job-name={name}{suffix}
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
{lines}set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
{modules}
source {venv}/bin/activate
set -u
export PYTHONPATH="$PWD/code${{PYTHONPATH:+:$PYTHONPATH}}" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"""

SUBMIT = """#!/bin/bash
# Submits what is not finished yet: extraction -> fits (job array) -> report.  May be run again at any time.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs runs
set +u
{modules}
source {venv}/bin/activate
set -u
if ! python -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "$(python --version 2>&1) in {venv} is too old: fitLARBED needs Python 3.10 or newer. Nothing was submitted."
  exit 1
fi
export PYTHONPATH="$PWD/code${{PYTHONPATH:+:$PYTHONPATH}}"
if [ -s jobs.txt ] && squeue -h -j "$(paste -sd, jobs.txt)" 2>/dev/null | grep -q .; then
  echo "jobs of this folder are still in the queue: $(paste -sd' ' jobs.txt)"; exit 0
fi
if python nomad_hpc.py finished; then
  echo "this job is finished: its results are in NOMAD, its data here were deleted (delete cleaned.json to repeat it)"; exit 0
fi
rm -f cleaned.json
python -m fitlarbed.job push config.json || true
: > jobs.txt
DEP=""
if [ ! -f intensities.npz ]; then
  J=$(sbatch --parsable extract.slurm); J=${{J%%;*}}; echo "$J" >> jobs.txt; DEP="--dependency=afterok:$J"
  echo "submitted extraction: $J"
fi
TODO=$(python -m fitlarbed.job todo config.json)
if [ -n "$TODO" ]; then
  J=$(sbatch --parsable $DEP --array="$TODO%{max_parallel}" fit.slurm); J=${{J%%;*}}; echo "$J" >> jobs.txt
  DEP="--dependency=afterany:$J"
  echo "submitted fits $TODO: $J"
fi
J=$(sbatch --parsable $DEP report.slurm); J=${{J%%;*}}; echo "$J" >> jobs.txt
echo "submitted report: $J"
"""


# ---------------------------------------------------------------------------------------------- configuration
def make_config(name, crystal, zone, gx, thickness, model, fit, runs, data=None, extraction=None, intensities=None,
                slurm=None, nomad=None, frame=None, extraction3d=None, search="many", cleanup=False):
    """data: dict(files=[dict(upload_id, path)]) for raw data that the cluster pulls from NOMAD, or intensities: name
    of an .npz in the job folder.  runs: list of dicts that override the fit options (start, seed, g_data, ...);
    "structure_scale" multiplies the start values of a known structure, "thickness" the start thickness.  search: "many"
    (independent runs) or "swarm" (the runs inform each other, except starts from the known structure; search.py).  cleanup: delete data and results on
    the cluster when all fits are finished and the results have been read back from NOMAD."""
    d = lambda o: asdict(o) if hasattr(o, "__dataclass_fields__") else dict(o or {})
    return dict(version=1, name=name, crystal=crystal.to_dict(), zone=list(map(float, zone)), gx=list(map(float, gx)),
                thickness=float(thickness), data=data, extraction=d(extraction) if extraction is not None else None,
                frame=frame, extraction3d=d(extraction3d) if extraction3d is not None else None,
                intensities=intensities, model=d(model), fit=d(fit), runs=list(runs), search=search, cleanup=bool(cleanup),
                slurm=dict(SLURM_DEFAULTS, **(slurm or {})), nomad=nomad)


def load_config(path):
    with open(path) as f:
        c = json.load(f)
    c["_dir"] = os.path.dirname(os.path.abspath(path))
    return c


def _p(c, *a):
    return os.path.join(c["_dir"], *a)


def frame_of(c, inten=None):
    """Frame of the job; three-dimensional data sets carry their orientation with them."""
    x = cr.Crystal.from_dict(c["crystal"])
    f = (inten.meta.get("frame") if inten is not None else None) or c.get("frame")
    return cr.Frame.from_dict(x, f) if f else cr.Frame(x, tuple(c["zone"]), tuple(c["gx"]))


def _tuples(d, cls):
    """Options from JSON (lists -> tuples, unknown keys ignored)."""
    t = lambda v: tuple(t(x) for x in v) if isinstance(v, list) else v
    return cls(**{k: t(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def export(job_dir, cfg, intensities=None):
    """Write the job folder: config.json, code/, SLURM scripts, intensities.npz (if given)."""
    import re
    s = cfg["slurm"]
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,60}", cfg["name"]):
        raise ValueError("job name: only letters, digits, - and _")
    for k, v in s.items():
        if not re.fullmatch(r"[A-Za-z0-9_\-./:~,@=+ ]*", str(v)):
            raise ValueError(f"cluster setting {k}: special characters are not allowed")
    os.makedirs(job_dir, exist_ok=True)
    write_text(os.path.join(job_dir, "config.json"), json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")},
                                                                indent=1))
    src, code = os.path.dirname(os.path.abspath(__file__)), os.path.join(job_dir, "code", "fitlarbed")
    if os.path.isdir(code):
        shutil.rmtree(code)
    shutil.copytree(src, code, ignore=shutil.ignore_patterns("__pycache__", "*.so", "app.py"))
    shutil.copy2(os.path.join(src, "nomad_hpc.py"), os.path.join(job_dir, "nomad_hpc.py"))
    if intensities is not None:
        intensities.save(os.path.join(job_dir, "intensities.npz"))
    venv = s["venv"].replace("~/", "$HOME/", 1)
    mods = "module load " + s["modules"] if s["modules"].strip() else "# (no modules)"
    acc = f"#SBATCH --account={s['account']}\n" if s["account"] else ""
    mail = f"#SBATCH --mail-type=END,FAIL\n#SBATCH --mail-user={s['email']}\n" if s["email"] else ""
    part = lambda q: f"#SBATCH --partition={q}\n" if q else ""
    gpu = part(s["partition"]) + acc + (f"#SBATCH --gres={s['gres']}\n" if s["gres"] else "")
    cpu = (part(s["partition_extract"]) + acc) if s["partition_extract"] else gpu
    h = dict(name=cfg["name"], cpus=s["cpus"], mem=s["mem"], modules=mods, venv=venv)
    for fn, suffix, t, lines, cmd in (
            ("extract.slurm", "_extract", s["time_extract"], cpu, "python -m fitlarbed.job extract config.json"),
            ("fit.slurm", "_fit", s["time_fit"], gpu, "srun python -m fitlarbed.job fit config.json"),
            ("report.slurm", "_report", "01:00:00", cpu + mail, "python -m fitlarbed.job report config.json")):
        write_text(os.path.join(job_dir, fn), HEAD.format(suffix=suffix, time=t, lines=lines, **h) + cmd + "\n")
    write_text(os.path.join(job_dir, "submit.sh"), SUBMIT.format(venv=venv, modules=mods, max_parallel=int(s["max_parallel"])))
    os.chmod(os.path.join(job_dir, "submit.sh"), 0o755)
    return job_dir


def stage(job_dir, cfg, api_url, token, host="hpc", token_days=30, progress=None, log=print, api=None,
          job_token="", cluster_url=None):
    """Store the job folder in the NOMAD project cfg["nomad"] and make the start script with a token for the
    cluster (part of the script only, never stored in NOMAD).  api_url: address of NOMAD from here; cluster_url: from
    the cluster (default cfg["nomad"]["api"]: inside NOMAD, the dashboard reaches the API at an internal address that
    the cluster cannot reach).  Returns dict(script, command, token_days, files)."""
    from . import nomad_hpc as nh
    nm, s = cfg["nomad"], cfg["slurm"]
    api = api or nh.Api(api_url, token, log=log)
    if str(job_token).strip():
        tok = str(job_token).strip()
        days, kind = nh.token_days_left(tok), "the token entered for the cluster"
        nh.Api(api_url, tok, log=log, retries=1).listdir(nm["upload_id"])                 # fails here, not on the cluster
    else:
        tok, days, kind = api.job_token(token_days, name="fitLARBED " + cfg["name"])
    items = []
    for root, dirs, files in os.walk(job_dir):
        skip = ("__pycache__",) + (("runs", "logs", "data", "report", "swarm") if root == job_dir else ())
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            if not f.startswith("."):
                p = os.path.join(root, f)
                items.append((p, os.path.relpath(p, job_dir).replace(os.sep, "/")))
    nh.push(api, nm["upload_id"], items, nm["folder"], nm.get("chunk_mb", nh.DEFAULT_CHUNK_MB), progress, log)
    script = nh.bootstrap_script(cfg["name"], cluster_url or nm.get("api") or api_url, nm["upload_id"], nm["folder"], tok, modules=s["modules"],
                                 venv=s["venv"], chunk_mb=nm.get("chunk_mb", nh.DEFAULT_CHUNK_MB), torch=s["torch"])
    return dict(script=script, command=nh.start_command(script, host, cfg["name"]), token_days=days, token_kind=kind,
                files=len(items))


# ---------------------------------------------------------------------------------------------- steps
def push(c, paths, sub="", log=print):
    """Send result files to <folder>/results/<sub> of the NOMAD project; failures are kept for a later push."""
    nm = c.get("nomad")
    if not nm:
        return
    from . import nomad_hpc as nh
    items = [(p, os.path.basename(p)) for p in paths if os.path.isfile(p)]
    try:
        tok = os.environ.get("NOMAD_TOKEN") or open(_p(c, ".nomad_token")).read().strip()
        api = nh.Api(nm["api"], tok, log=log, retries=2)
        nh.push(api, nm["upload_id"], items, "/".join(x for x in (nm["folder"].strip("/"), "results", sub) if x),
                nm.get("chunk_mb", nh.DEFAULT_CHUNK_MB), log=log)
        ok = True
    except (nh.TransferError, OSError) as e:
        log(f"results not sent to NOMAD yet ({e}); run: python -m fitlarbed.job push config.json")
        ok = False
    os.makedirs(_p(c, "unsent"), exist_ok=True)
    mark = _p(c, "unsent", (sub or "top").replace("/", "_") + ".json")
    if ok:
        if os.path.exists(mark):
            os.remove(mark)
    else:
        with open(mark, "w") as f:
            json.dump(dict(paths=list(paths), sub=sub), f)


def push_pending(c, log=print):
    for f in sorted(glob.glob(_p(c, "unsent", "*.json"))):
        with open(f) as h:
            d = json.load(h)
        push(c, d["paths"], d["sub"], log)


def run_extract(c, log=print):
    from .io import LarbedData
    from .pipeline import ExtractSettings, run
    out = _p(c, "intensities.npz")
    if os.path.exists(out):
        return
    files = sorted(glob.glob(_p(c, "data", "*")))
    if not files:
        raise FileNotFoundError("no data files in data/: run the start script again to fetch them from NOMAD")
    data = LarbedData(files)
    log(data.summary())
    last = [0.0]

    def prog(f, t=""):
        if f >= 1 or time.time() - last[0] > 20:
            last[0] = time.time()
            log(f"{100 * f:3.0f} % {t}", flush=True)
    if c.get("extraction3d"):
        from .pipeline3d import Settings3D, run3d
        r, st = run3d(data, cr.Crystal.from_dict(c["crystal"]), _tuples(c["extraction3d"], Settings3D), prog)
    else:
        r, st = run(data, frame_of(c), _tuples(c["extraction"], ExtractSettings), prog)
    for n in st.notes:
        log(n)
    r.save(out + ".part.npz")
    replace(out + ".part.npz", out)
    push(c, [out], log=log)


def run_fit(c, k, log=print, device=None, epochs=None):
    from .extract import Intensities
    from .fit import FitOptions, make_fit
    from .model import ModelOptions
    r = dict(c["runs"][k])
    d = _p(c, "runs", run_name(c, k))
    os.makedirs(d, exist_ok=True)
    ck, done = os.path.join(d, "fit.npz"), os.path.join(d, "done")
    if os.path.exists(done):
        return d
    inten = Intensities.load(_p(c, "intensities.npz"))
    mo = _tuples({**c["model"], "energy_eV": inten.meta.get("energy_eV", 200e3)}, ModelOptions)
    fo = _tuples({**c["fit"], **{q: v for q, v in r.items() if q in FitOptions.__dataclass_fields__}}, FitOptions)
    if epochs:
        fo.epochs = epochs
    told = [0.0]

    def film(q, text):
        if time.time() - told[0] > 20:
            told[0] = time.time()
            log(f"{100 * q:3.0f} % {text}", flush=True)
    f = make_fit(frame_of(c, inten), inten, mo, fo, float(r.get("thickness", c["thickness"])), device,
                 **(dict(film=_p(c, "film.npz"), progress=film) if mo.kind == "layers" else {}))
    for n in getattr(f, "notes", []):
        log("film: " + n)
    if r.get("structure_scale"):
        f.set_u(f.u_start * float(r["structure_scale"]))
    if os.path.exists(ck):
        try:
            f.restore(ck)
            log(f"continuing at epoch {f.epoch}")
        except Exception as e:  # noqa: BLE001
            log(f"checkpoint not used ({e})")
    log(f"{run_name(c, k)}: {f.n_obs} intensities, {len(f.model.uhkl)} structure factors, " + (
        f"{len(f.model.hk)} rods, {len(f.model.stacks)} stacks" if mo.kind == "layers" else
        f"up to {f.model.strong.shape[1]} strong + {f.model.weak.shape[1]} weak beams") + f", device {f.model.dev}")
    if f.model.dev.type == "cpu" and os.environ.get("SLURM_JOB_ID") and c["slurm"].get("gres"):
        import torch
        log(f"WARNING: a GPU was requested, but torch {torch.__version__} does not find one; the fit runs on the CPU (slow). "
            "Usual reason: this torch needs a newer GPU driver than the node has.", flush=True)
    t0, last, hook = time.time(), [time.time()], None
    if c.get("search") == "swarm" and fo.start != "structure":
        from .search import Board, Particle
        hook = Particle(f, Board(_p(c, "swarm")), k, every=max(4, fo.epochs // 40), log=lambda t: log("swarm, " + t, flush=True))

    def prog(q, text):
        log(text, flush=True)
        if time.time() - last[0] > 600:                        # progress visible in NOMAD every 10 min
            last[0] = time.time()
            _status(d, f, time.time() - t0, False)
            push(c, [os.path.join(d, "status.json")], "runs/" + run_name(c, k), log)
    f.run(progress=prog, checkpoint=ck, every=max(1, fo.epochs // 40), hook=hook)
    _status(d, f, time.time() - t0, True)
    open(done, "w").close()
    push(c, [ck, os.path.join(d, "status.json")], "runs/" + run_name(c, k), log)
    return d


def _status(d, f, seconds, finished):
    r = f.result()
    with open(os.path.join(d, "status.json"), "w") as h:
        json.dump(dict(epoch=f.epoch, epochs=f.o.epochs, finished=finished, chi2=f.history[-1][0], R=f.history[-1][1],
                       thickness=r["thickness"], shells=r["shells"], cc=r["cc"], seconds=seconds,
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), h, indent=1)


def collect(run_dirs):
    """Finished or running fits, best misfit first: list of dict(name, meta, status, arrays)."""
    out = []
    for d in run_dirs:
        p = os.path.join(d, "fit.npz")
        if os.path.exists(p):
            z = load_npz(p)
            h = z["history"]
            out.append(dict(name=os.path.basename(os.path.normpath(d)), meta=json.loads(str(z["meta"])), z=z,
                            chi2=float(h[-1, 0]), R=float(h[-1, 1]), epochs=len(h)))
    return sorted(out, key=lambda q: q["chi2"])


def write_table(path, z, frame):
    """Structure factors as CSV."""
    g = np.linalg.norm(frame.g(z["hkl"]), axis=1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h", "k", "l", "g_invA", "Re_U", "Im_U", "abs_U", "phase_deg", "Re_U_absorptive",
                    "Im_U_absorptive", "Re_U_structure", "Im_U_structure", "within_reach_of_scan"])
        q = z["reached"] if "reached" in z else np.ones(len(g), bool)
        for h, s, u, a, m, r in zip(z["hkl"], g, z["u_aligned"], z["u_absorptive"], z["u_model"], q):
            w.writerow([*map(int, h), f"{s:.5f}"] + [f"{v:.6g}" for v in (
                u.real, u.imag, abs(u), np.degrees(np.angle(u)), a.real, a.imag, m.real, m.imag)] + [int(r)])


def figure(runs, frame):
    """Summary figure: misfit of all runs, U_g against the structure model, projected potential of the best run."""
    from matplotlib.figure import Figure

    from .potential import projection
    blue, orange, grey = "#257de0", "#f47230", "#9c9c9c"
    f = Figure(figsize=(13, 4.2), layout="constrained")
    ax = f.subplots(1, 3)
    for r in runs[::-1]:
        ax[0].semilogy(r["z"]["history"][:, 0], color=blue if r is runs[0] else grey, lw=2 if r is runs[0] else 1)
    ax[0].set(xlabel="epoch", ylabel="misfit (chi2)", title="Misfit" if len(runs) == 1 else f"Best of {len(runs)}: {runs[0]['name']}")
    z = runs[0]["z"]
    q = z["reached"] if "reached" in z else np.ones(len(z["hkl"]), bool)      # layer model: what the scan determines
    g = np.linalg.norm(frame.g(z["hkl"]), axis=1)[q]
    ax[1].plot(g, abs(z["u_model"][q]), "o", ms=7, mfc="none", mec=grey, label="structure model")
    ax[1].plot(g, abs(z["u_aligned"][q]), ".", ms=6, color=orange, label="fit")
    ax[1].set(xlabel="|g| (1/Å)", ylabel="|U| (1/Å²)", title="Structure factors" if q.all() else "Structure factors within reach of the scan")
    ax[1].legend(frameon=False)
    x, y, v = projection(z["u_aligned"], z["hkl"], frame, runs[0]["meta"]["model"]["energy_eV"],  # zone axis; HOLZ: sinc
                         slab=float(runs[0]["meta"].get("thickness") or 0) or 30.0, cells=1.5)
    im = ax[2].imshow(v.T, origin="lower", extent=(0, x[-1], 0, y[-1]), cmap="gray")
    ax[2].set(xlabel="x (Å)", ylabel="y (Å)", title="Projected potential from the fit")
    f.colorbar(im, ax=ax[2], label="V", shrink=.8)
    for a in ax[:2]:
        a.spines[["top", "right"]].set_visible(False)
    return f


def run_report(c, log=print):
    runs = collect(sorted(glob.glob(_p(c, "runs", "*"))))
    if not runs:
        log("no results yet")
        return None
    f3 = runs[0]["meta"].get("frame")
    frame = cr.Frame.from_dict(cr.Crystal.from_dict(c["crystal"]), f3) if f3 else frame_of(c)
    d = _p(c, "report")
    os.makedirs(d, exist_ok=True)
    rows = [dict(run=r["name"], chi2=r["chi2"], R=r["R"], epochs=r["epochs"], thickness=r["meta"]["thickness"],
                 cc_model=r["meta"]["cc"], shells=r["meta"]["shells"]) for r in runs]
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(dict(job=c["name"], best=rows[0]["run"], runs=rows, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       frame=frame.to_dict(), crystal=frame.crystal.to_dict(),
                       energy_eV=runs[0]["meta"]["model"]["energy_eV"]), f, indent=1)
    write_table(os.path.join(d, "structure_factors.csv"), runs[0]["z"], frame)
    extra = []
    if "stacks" in runs[0]["z"]:
        z = runs[0]["z"]
        extra = ["stacks.csv"]
        with open(os.path.join(d, "stacks.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["share_of_area", "layers", "stack (+ or - twin, lateral position; beam enters at the first layer)"])
            for i in np.argsort(-z["stack_shares"]):
                w.writerow([f"{z['stack_shares'][i]:.4f}", len(str(z["stacks"][i])) // 2, "'" + str(z["stacks"][i])])
    figure(runs, frame).savefig(os.path.join(d, "report.png"), dpi=140)
    for r in rows:
        log(f"{r['run']:28s} chi2 {r['chi2']:9.3f}  R {100 * r['R']:5.1f} %  t {r['thickness']:6.1f} A  "
            f"cc(model) {r['cc_model']:.3f}")
    push(c, [os.path.join(d, n) for n in ("summary.json", "structure_factors.csv", "report.png", *extra)], log=log)
    return rows


def clean(c, log=print):
    """Free the space on the cluster; see nomad_hpc.clean."""
    from . import nomad_hpc as nh
    push_pending(c, log)
    try:
        return nh.clean(c["_dir"], log)
    except (OSError, ValueError, KeyError) as e:
        log(f"data on the cluster not deleted completely: {e}")


def todo(c):
    """Runs without a result as SLURM array specification, e.g. "0,2,3"."""
    return ",".join(str(k) for k in range(len(c["runs"])) if not os.path.exists(_p(c, "runs", run_name(c, k), "done")))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fitlarbed.job")
    ap.add_argument("command", choices=["extract", "fit", "report", "push", "todo", "clean", "local"])
    ap.add_argument("config")
    ap.add_argument("--run", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args(argv)
    c = load_config(a.config)
    if a.command == "extract":
        run_extract(c)
    elif a.command == "fit":
        run_fit(c, a.run, epochs=a.epochs)
    elif a.command == "report":
        if run_report(c) and c.get("cleanup"):
            clean(c)
    elif a.command == "clean":
        clean(c)
    elif a.command == "push":
        push_pending(c)
    elif a.command == "todo":
        print(todo(c))
    else:
        run_extract(c)
        for k in range(len(c["runs"])):
            run_fit(c, k, epochs=a.epochs)
        run_report(c)


if __name__ == "__main__":
    main()
