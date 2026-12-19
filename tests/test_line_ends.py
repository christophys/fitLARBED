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


def test_old_python_is_refused_or_replaced(tmp_path):
    """submit.sh sends nothing with Python 3.6; the start script makes a new environment with a suitable Python."""
    import sys
    c = config()
    venv = tmp_path / "venv" / "bin"
    c["slurm"]["venv"] = str(tmp_path / "venv")
    d = jb.export(str(tmp_path / "job"), c)
    venv.mkdir(parents=True)
    (venv / "activate").write_text(f'export PATH="{venv}:$PATH"\n')
    (venv / "python").write_text('#!/bin/bash\n[ "$1" = --version ] && echo "Python 3.6.8"\n[ "$1" = --version ]\n')
    (venv / "python").chmod(0o755)
    r = subprocess.run(["bash", os.path.join(d, "submit.sh")], capture_output=True, text=True)
    assert r.returncode == 1 and "Python 3.6.8" in r.stdout and "Nothing was submitted" in r.stdout, r.stdout + r.stderr
    s = nh.bootstrap_script("win", "https://n", "U", "f", "t", venv=str(tmp_path / "venv"), base=str(tmp_path / "jobs"))
    s = s[s.index('VENV="'):s.index('set +u; source "$VENV')]                        # only the part that makes the environment
    b = tmp_path / "bin"
    b.mkdir()
    (b / "python3.12").write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    (b / "python3.12").chmod(0o755)
    r = subprocess.run(["bash", "-c", "set -euo pipefail; PY=python3\n" + s], capture_output=True, text=True,
                       env=dict(os.environ, PATH=f"{b}:{os.environ['PATH']}"))
    assert r.returncode == 0 and "too old" in r.stdout, r.stdout + r.stderr
    v = subprocess.run([str(venv / "python"), "-c", "import sys; print(sys.version_info >= (3, 10))"], capture_output=True, text=True)
    assert v.stdout.strip() == "True" and len(list(tmp_path.glob("venv.old.*"))) == 1
