"""Jobs written on Windows have to run on Linux."""
import builtins
import os
import subprocess

from nomad_mock import TOKEN, MockNomad
from synthetic import frame

from fitlarbed import files
from fitlarbed import job as jb
from fitlarbed import nomad_hpc as nh


def windows_open(file, mode="r", *a, **k):
    """open as on Windows: text without an explicit newline gets CR LF."""
    if "b" not in mode and "r" not in mode and k.get("newline") is None and len(a) < 4:
        k["newline"] = "\r\n"
    return builtins.open(file, mode, *a, **k)


def config(name="win", seeds=1):
    F = frame()
    return jb.make_config(name, F.crystal, F.zone, F.gx, 100, {}, {}, [dict(start="kinematic", seed=seeds)])


def test_exported_scripts_have_unix_line_ends(tmp_path, monkeypatch):
    for m in (jb, files):
        monkeypatch.setattr(m, "open", windows_open, raising=False)
    d = jb.export(str(tmp_path / "job"), config())
    for f in ("submit.sh", "extract.slurm", "fit.slurm", "report.slurm", "config.json"):
        b = builtins.open(os.path.join(d, f), "rb").read()
        assert b"\r" not in b and b.count(b"\n") > 10, f
        if f != "config.json":
            subprocess.run(["bash", "-n", os.path.join(d, f)], check=True)


def test_start_script_repairs_and_takes_the_newest_settings(tmp_path):
    nomad, home = MockNomad(), tmp_path / "home"
    venv = home / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")
    for n in ("python",):                                                         # "environment is complete"
        (venv / n).write_text("#!/bin/bash\nexit 0\n")
        (venv / n).chmod(0o755)
    for k, seed in enumerate((3, 4)):                                             # stored twice, settings of the same size
        d = jb.export(str(tmp_path / f"job{k}"), config(seeds=seed))
        for root, _, names in os.walk(d):
            for n in names:
                p = os.path.join(root, n)
                nomad.uploads["U1"]["hpc_jobs/win/" + os.path.relpath(p, d).replace(os.sep, "/")] = open(p, "rb").read()
        nomad.uploads["U1"]["hpc_jobs/win/submit.sh"] = b"#!/bin/bash\r\necho submitted-here\r\n"
        s = nh.bootstrap_script("win", nomad.url, "U1", "hpc_jobs/win", TOKEN, venv=str(home / "venv"), base=str(home / "jobs"))
        (tmp_path / "start.sh").write_text(s)
        env = dict(os.environ, HOME=str(home), PATH=str(venv) + os.pathsep + os.environ["PATH"])
        r = subprocess.run(["bash", str(tmp_path / "start.sh")], capture_output=True, text=True, env=env)
        assert r.returncode == 0 and "submitted-here\n" in r.stdout, r.stdout + r.stderr
        assert f'"seed": {seed}' in (home / "jobs" / "win" / "config.json").read_text()
        assert b"\r" not in (home / "jobs" / "win" / "fit.slurm").read_bytes()
