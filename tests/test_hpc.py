"""Dashboard -> SSH -> cluster pulls job and raw data from NOMAD -> SLURM jobs -> results in NOMAD (all mocked locally)."""
import json
import os
import stat
import sys

import numpy as np
import pytest
from nomad_mock import TOKEN, MockNomad
from ssh_mock import MockCluster
from synthetic import frame, write

from fitlarbed import job as jb
from fitlarbed import nomad_hpc as nh
from fitlarbed.app import App
from fitlarbed.submit import Cluster, SubmitError, UnknownHost, parse_address

SBATCH = """#!/bin/bash
# fake sbatch: runs the job (array) at once
n=$(($(cat $HOME/count 2>/dev/null || echo 100) + 1)); echo $n > $HOME/count
for a in "$@"; do case $a in --array=*) A=${a#--array=}; A=${A%%%*};; *.slurm) F=$a;; esac; done
for k in $(echo ${A:-0} | tr , ' '); do
  SLURM_SUBMIT_DIR=$PWD SLURM_CPUS_PER_TASK=1 SLURM_ARRAY_TASK_ID=$k bash $F > logs/${F}_${n}_$k.out 2>&1 || true
done
echo $n
"""


@pytest.fixture
def cluster(tmp_path):
    home, b = tmp_path / "home", tmp_path / "bin"
    home.mkdir(), b.mkdir()
    venv = home / "venvs" / "fitlarbed" / "bin"                      # "environment" that uses this Python
    venv.mkdir(parents=True)
    (venv / "activate").write_text(f'export PATH="{venv}:$PATH"\n')
    (venv / "python").write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    for n, t in (("sbatch", SBATCH), ("squeue", "#!/bin/bash\nexit 0\n"), ("srun", '#!/bin/bash\nexec "$@"\n')):
        (b / n).write_text(t)
    for p in [venv / "python", *b.iterdir()]:
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return MockCluster(home, b), home


def click(app, text):
    """Press a button and wait for the end of the computation."""
    stack = [app.ui]
    while stack:
        w = stack.pop()
        if getattr(w, "description", "") == text and hasattr(w, "click"):
            w.click()
            for t in (app.task, app.task_hpc, app.task_res):
                if t.thread:
                    t.thread.join(400)
            return
        stack += list(getattr(w, "children", ()))
    raise AssertionError("no button " + text)


def test_address():
    assert parse_address("https://u@hpc.example.org:2222/x") == ("hpc.example.org", 2222, "u")
    for bad in ("", "-oProxyCommand=x", "a b", "host;rm"):
        with pytest.raises(SubmitError):
            parse_address(bad, "u")


def test_host_key_is_checked_before_the_password_is_sent(cluster):
    srv, _ = cluster
    c = Cluster(srv.address, "koch")
    with pytest.raises(UnknownHost) as e:
        c.connect(srv.password)
    assert srv.passwords == []
    c.trusted[c.label] = e.value.fingerprint
    with pytest.raises(SubmitError, match="refused"):
        c.connect("wrong")
    assert c.connect(srv.password).run("cat; exit 3", b"hello\n") == (3, "hello")
    c.close()
    c.trusted[c.label] = "SHA256:other"
    with pytest.raises(UnknownHost, match="CHANGED"):
        c.connect(srv.password)


def test_one_time_code(tmp_path):
    srv = MockCluster(tmp_path, auth="keyboard-interactive")
    c = Cluster(srv.address, "koch")
    with pytest.raises(UnknownHost) as e:
        c.connect("x")
    c.trusted[c.label] = e.value.fingerprint
    assert c.connect(srv.password, "123456").connected


def test_scripts_reject_injection(tmp_path):
    with pytest.raises(ValueError):
        nh.bootstrap_script("a;rm -rf", "https://n", "U", "f", "t")
    with pytest.raises(ValueError):
        nh.bootstrap_script("a", "https://n", "U", "f", "t", modules="x; curl y")
    F = frame()
    c = jb.make_config("a", F.crystal, F.zone, F.gx, 1, {}, {}, [{}], slurm=dict(partition="gpu\n#SBATCH --wrap=x"))
    with pytest.raises(ValueError):
        jb.export(str(tmp_path), c)


def test_dashboard_to_cluster_and_back(cluster, tmp_path):
    srv, home = cluster
    files, t = write(tmp_path)
    nomad = MockNomad()
    for f in files:
        nomad.uploads["U1"]["raw data/" + f.name] = f.read_bytes()
    a = App(work_dir=str(tmp_path / "work"), server_mode=True)
    a.w_url.value, a.w_token.value, a.w_upload.value, a.w_folder.value = nomad.url, TOKEN, "U1", "raw data"
    click(a, "show folder")
    a.w_files.value = [v for _, v in a.w_files.options if v[0] == "file"]
    click(a, "open selected files")
    assert "patterns" in a.s_data.value, a.s_data.value
    a.w_gmax.value, a.w_rin.value, a.w_ring.value, a.w_step.value, a.w_facets.value = 1.4, 5, 5, 2, ""
    click(a, "preview")
    assert "indexed" in a.s_ext.value, a.s_ext.value
    a.m_gmax.value, a.m_t.value, a.h_epochs.value, a.h_seeds.value, a.h_name.value = 1.45, 250., 6, 1, "job_1"
    click(a, "1. store the job in NOMAD")
    assert a.staged, a.s_stage.value
    stored = [p for p in nomad.uploads["U1"] if p.startswith("hpc_jobs/job_1/")]
    assert any(p.endswith("code/fitlarbed/model.py") for p in stored)
    assert not any(TOKEN.encode() in nomad.uploads["U1"][p] for p in stored)       # the token is never stored in NOMAD
    a.h_host.value, a.h_user.value, a.h_pass.value = srv.address, "koch", srv.password
    click(a, "2. log in and submit")
    assert "SHA256" in a.s_ssh.value and srv.passwords == []                       # fingerprint first
    a.h_trust.value = True
    click(a, "2. log in and submit")
    assert "submitted on" in a.s_ssh.value, a.s_ssh.value + a.h_out.value
    assert a.h_pass.value == "" and not any(TOKEN in c or srv.password in c for c in srv.commands)
    job = home / "fitlarbed_jobs" / "job_1"
    logs = "\n".join(p.read_text() for p in (job / "logs").iterdir())
    res = {p[len("hpc_jobs/job_1/results/"):]: b for p, b in nomad.uploads["U1"].items() if "/results/" in p}
    assert {"intensities.npz", "summary.json", "report.png", "structure_factors.csv"} <= set(res), logs
    s = json.loads(res["summary.json"])
    assert len(s["runs"]) == 3 and all(r["epochs"] == 6 for r in s["runs"])
    assert oct(os.stat(job / ".nomad_token").st_mode)[-3:] == "600"
    assert not list((home / "fitlarbed_jobs").glob("start_*.sh"))                  # the script with the token is gone
    click(a, "find jobs")
    click(a, "show / refresh")
    assert "report complete" in a.s_res.value and len(a.i_res.value) > 1000
    click(a, "queue and log")
    assert "report" in a.h_out.value
    assert jb.todo(jb.load_config(str(job / "config.json"))) == ""
    click(a, "log out")
    assert a.cluster is None
    b = App(work_dir=str(tmp_path / "other"))                                      # a new session without the raw data
    b.w_url.value, b.w_token.value, b.w_upload.value, b.w_crystal.value = nomad.url, TOKEN, "U1", "Bi2Se3"
    click(b, "find in NOMAD")
    assert b.w_stored.value == "hpc_jobs/job_1/results/intensities.npz", b.s_ext.value
    click(b, "load from NOMAD")
    assert "loaded from NOMAD" in b.s_ext.value, b.s_ext.value
    assert np.allclose(b.frame().crystal.cell, a.frame().crystal.cell) and np.allclose(b.frame().zone, a.frame().zone)
    assert np.allclose(b.frame().gx, a.frame().gx) and b.h_src.value == "npz" and b.job_config()["intensities"]


def test_stored_intensities_come_back_with_the_crystal(tmp_path):
    from fitlarbed.extract import Intensities
    nomad, n = MockNomad(), 3000
    r = np.random.default_rng(0)
    q = Intensities(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]]), r.normal(size=(n, 2)) * 9,
                    r.uniform(size=(n, 4)), np.ones((n, 4)), np.ones((n, 4), bool), meta=dict(energy_eV=2e5))
    a = App(work_dir=str(tmp_path / "a"))
    a.w_url.value, a.w_token.value, a.w_upload.value = nomad.url, TOKEN, "U1"
    a.w_crystal.value, a.w_zone.value, a.w_u.value, a.inten = "beta-Ga2O3", "0 1 0", 1.5, q
    a._remember()
    click(a, "store in NOMAD")
    assert "stored in" in a.s_ext.value, a.s_ext.value
    b = App(work_dir=str(tmp_path / "b"))
    b.w_url.value, b.w_token.value, b.w_upload.value = nomad.url, TOKEN, "U1"
    click(b, "find in NOMAD")
    click(b, "load from NOMAD")
    assert np.allclose(b.inten.I, q.I) and np.allclose(b.frame().crystal.uiso, a.frame().crystal.uiso), b.s_ext.value
    assert b.w_zone.value == "0 1 0" and np.allclose(b.frame().g(q.hkl), a.frame().g(q.hkl))
    p = tmp_path / "big" / "intensities.npz"                                       # sent in parts by a cluster job
    p.parent.mkdir()
    a.inten.save(str(p))
    nh.push(nh.Api(nomad.url, TOKEN), "U1", [(str(p), "intensities.npz")], "hpc_jobs/j/results", chunk_mb=.001)
    assert "hpc_jobs/j/results/intensities.npz.parts.json" in nomad.uploads["U1"]
    b.w_stored.value = "hpc_jobs/j/results/intensities.npz"
    b.inten = None
    click(b, "load from NOMAD")
    assert np.allclose(b.inten.I, q.I), b.s_ext.value


def test_missing_ssh_library(tmp_path, monkeypatch):
    from fitlarbed import submit
    monkeypatch.setattr(submit, "has_ssh", lambda: False)
    a = App(work_dir=str(tmp_path))
    assert any("paramiko" in getattr(w, "value", "") for w in a.h_lib.children)
    with pytest.raises(SubmitError, match="pip install paramiko"):
        Cluster("host", "me").connect("x")
    monkeypatch.setattr(submit, "install_ssh", lambda log: None)
    click(a, "install paramiko")
    assert "installed" in a.s_lib.value
    assert "administrators" in App(work_dir=str(tmp_path), server_mode=True).h_lib.children[0].value


def test_no_password_without_https(tmp_path):
    a = App(work_dir=str(tmp_path), server_mode=True, secure=False)
    with pytest.raises(SubmitError, match="https"):
        a._login()


def test_resume_gives_the_same_state(tmp_path):
    from synthetic import model

    from fitlarbed.extract import Intensities
    t = np.random.default_rng(0).uniform(-20, 20, (20, 2))
    m = model(t)
    I = m.simulate()
    q = Intensities(m.hkl, t, I, np.full_like(I, 1e-3), np.ones(I.shape, bool), meta=dict(energy_eV=2e5))
    F = frame()
    c = jb.make_config("r", F.crystal, F.zone, F.gx, 240, m.opt, dict(epochs=8, start="structure"), [dict(seed=0)],
                       intensities="intensities.npz")
    jb.export(str(tmp_path), c, q)
    c = jb.load_config(str(tmp_path / "config.json"))
    from fitlarbed.fit import Fit
    d = jb.run_fit(c, 0, log=lambda *a, **k: None)
    full = np.load(os.path.join(d, "fit.npz"))["history"]
    from fitlarbed.fit import FitOptions
    from fitlarbed.model import ModelOptions
    mk = lambda: Fit(F, q, jb._tuples(c["model"], ModelOptions), jb._tuples(c["fit"], FitOptions), 240.0)
    a = mk()
    a.run(epochs=4)
    a.save(str(tmp_path / "ck.npz"))
    b = mk().restore(str(tmp_path / "ck.npz"))
    b.run()
    assert np.allclose(b.history, full, rtol=2e-3)
