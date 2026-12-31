"""Dashboard: defaults, display of the patterns, several things at the same time, owner of the NOMAD project."""
import threading

import pytest  # noqa: F401

import numpy as np
from nomad_mock import TOKEN, MockNomad
from synthetic import model, scan, true_map, write
from test_hpc import click

from fitlarbed import crystal as cr
from fitlarbed.app import App
from fitlarbed.extract import Intensities


def intensities():
    t = true_map(scan(5, 2.4))
    m = model(t, gmax=.9)
    I = m.simulate()
    return Intensities(m.hkl, t, I, .01 * I + 1e-5, np.ones(I.shape, bool), meta=dict(energy_eV=2e5))


def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("FITLARBED_NOMAD_API", raising=False)
    a = App(work_dir=str(tmp_path))
    assert a.w_url.value == "https://nomad.physik.hu-berlin.de/backend/api/v1"
    assert not a.m_centro.value and not a.options()[0].centro and a.h_search.value == "swarm"
    assert cr.inversion_at_origin(cr.mgo()) and cr.inversion_at_origin(cr.bi2se3()) and not cr.inversion_at_origin(cr.knbo())
    assert "ticking halves" in a.s_centro.value
    a.m_centro.value, a.w_crystal.value = True, "K2Nb14O36"
    assert "remove the tick" in a.s_centro.value


def test_scale_of_the_pattern(tmp_path):
    names, _ = write(tmp_path)
    a = App(work_dir=str(tmp_path / "w"))
    a.w_local.value = str(tmp_path / "scan_*.nxs")
    click(a, "open local files")
    m, first = a._pat["m"], a.i_data.value
    assert a.d_box.layout.display == "" and 1 <= a.d_range.value[0] < a.d_range.value[1] <= m.max() * 1.001
    n = len(a.d_range.options)
    a.d_range.index = (n // 3, n - 1)
    assert a.i_data.value != first
    a.d_scale.value = "lin"
    assert a.d_range.value[0] == 0 and abs(a.d_range.options[-1][1] - m.max()) < 1e-3 * m.max()


def test_cut_turns_by_one_degree(tmp_path):
    a = App(work_dir=str(tmp_path))
    a._use(intensities())
    a._ewald()
    assert a.e_auto.value and abs(a.e_az.value) < .1                              # (2 0 0) lies along x
    left, right = a._arrows(a.e_az, -90, 90)
    old = a.i_ew.value
    right.click()
    assert a.e_az.value == 1 and not a.e_auto.value and a.i_ew.value != old
    a.e_az.value = 90
    right.click()
    assert a.e_az.value == -89
    left.click(), left.click()
    assert a.e_az.value == 89
    a.e_auto.value = True
    assert abs(a.e_az.value) < .1


def test_fit_job_and_results_at_the_same_time(tmp_path, monkeypatch):
    nomad = MockNomad()
    a = App(work_dir=str(tmp_path))
    a.w_url.value, a.w_token.value, a.w_upload.value = nomad.url, TOKEN, "U1"
    a._use(intensities())
    go, seen = threading.Event(), []

    def fit(cont=False):
        while not go.wait(.02):
            a.task.progress(.5, "fitting")
        seen.append("fit")
    monkeypatch.setattr(a, "_run_fit", fit)
    a.task.run(a._run_fit)
    a.h_src.value, a.h_name.value, a.m_gmax.value = "npz", "job_2", .9
    a.task_hpc.run(a._stage)
    a.task_res.run(a._jobs)
    for t in (a.task_hpc, a.task_res):
        t.thread.join(60)
    assert a.task.busy and "stored in hpc_jobs/job_2" in a.s_stage.value, a.s_stage.value or a.task_hpc.msg.value
    a.task.run(lambda: seen.append("second"))                                    # a second computation has to wait
    assert "still running" in a.task.msg.value
    go.set()
    a.task.thread.join(10)
    assert seen == ["fit"] and a.task_hpc.box.layout.display == ""


def test_owner_of_the_project(tmp_path):
    nomad = MockNomad()
    a = App(work_dir=str(tmp_path))
    a.w_url.value, a.w_token.value, a.w_upload.value, a.h_user.value = nomad.url, TOKEN, "U1", "mine"
    a.tabs.selected_index = 3
    a._owner_thread.join(10)
    assert (a.h_acc.value, a.h_mail.value, a.h_user.value) == ("tuser", "test.user@example.org", "mine")
    nomad.owner = "u7"                                                            # somebody else: name, but no address
    a.tabs.selected_index, a.w_upload.value = 0, "U1 "
    a._owner_key = None
    a.tabs.selected_index = 3
    a._owner_thread.join(10)
    assert (a.h_acc.value, a.h_mail.value, a.h_user.value) == ("other", "", "mine")
    assert "only to the owner" in a.s_owner.value


def test_pattern_is_selected_in_the_map(tmp_path):
    a = App(work_dir=str(tmp_path))
    q = intensities()
    a._use(q)
    m = a.e_map
    assert m.whole and len(m.pts) == len(q.tilts) and a.e_n.max == len(q.tilts) - 1
    p, t = np.array(m.pts), q.tilts
    assert np.corrcoef(p[:, 0], t[:, 0])[0, 1] > .999 and np.corrcoef(p[:, 1], t[:, 1])[0, 1] < -.999      # y upwards
    assert abs(np.ptp(p[:, 0]) / np.ptp(t[:, 0]) - np.ptp(p[:, 1]) / np.ptp(t[:, 1])) < .1                # same scale
    a._ewald()
    old = a.i_ew.value
    m.picked = [7, 1]                                                              # what a click sends
    assert a.e_show.value == "one" and a.e_n.value == 7 == m.sel and not m.whole and a.i_ew.value != old
    assert f"{t[7][0]:.1f}, {t[7][1]:.1f} mrad" in a.s_ew.value
    a.e_n.value = 3
    assert m.sel == 3
    a.e_show.value = "scan"
    assert m.whole


def test_unknown_owner_is_no_problem(tmp_path):
    nomad = MockNomad()
    nomad.owner = None
    a = App(work_dir=str(tmp_path))
    a.w_url.value, a.w_token.value, a.w_upload.value = nomad.url, TOKEN, "U1"
    a.tabs.selected_index = 3
    a._owner_thread.join(10)
    assert a.s_owner.value == a.logbox.value == a.h_acc.value == a.h_mail.value == ""


def test_cluster_gets_the_public_address(tmp_path, monkeypatch):
    """Inside NOMAD the app reaches the API at an internal address; the job for the cluster must use the public one."""
    from types import SimpleNamespace
    a = App(work_dir=str(tmp_path))
    inside = "http://localhost:8000/backend/api/v1"
    a.w_url.value = inside
    a.source = SimpleNamespace(client=SimpleNamespace(url=inside,
                                                      public_url="http://nomad.physik.hu-berlin.de/backend/api/v1"))
    a.secure = True                                                      # page loaded through https
    assert a._cluster_api() == "https://nomad.physik.hu-berlin.de/backend/api/v1"
    a.w_url.value = "https://other.example.org/api/v1"                  # results to another NOMAD: its own address
    assert a._cluster_api() == "https://other.example.org/api/v1"
    a.w_url.value, a.source = inside, SimpleNamespace(client=None)
    assert a._cluster_api() == inside                                    # nothing better known: kept, with a warning
    monkeypatch.setenv("FITLARBED_NOMAD_PUBLIC_API", "https://nomad.example.org/api/v1")
    assert a._cluster_api() == "https://nomad.example.org/api/v1"


def test_parameter_sets_saved_and_loaded(tmp_path, monkeypatch):
    from fitlarbed import presets
    monkeypatch.setenv("FITLARBED_SETTINGS_DIR", str(tmp_path / "sets"))
    a = App(work_dir=str(tmp_path / "w"))
    s = a.get_settings()
    assert "m_gmax" in s and "m_start" in s and not any("token" in k or k in ("w_url", "w_upload") for k in s)
    a.m_gmax.value, a.m_flip.value, a.m_start.value = 1.7, 10, "kinematic"
    a.p_name.value = "my set"
    a._preset_save()
    a.p_shared.value, a.p_name.value = True, "shared set"
    a._preset_save()
    names = sorted(t["name"] for t in presets.listing("local"))
    assert names == ["my set", "shared set"]
    b = App(work_dir=str(tmp_path / "w2"))
    b._presets_refresh()
    b.p_sel.value = [p for p, t in b._presets.items() if t["name"] == "my set"][0]
    b._preset_load()
    assert (b.m_gmax.value, b.m_flip.value, b.m_start.value) == (1.7, 10, "kinematic")
    b._preset_download()
    assert "base64," in b.p_link.value
    text = presets.dump(b.get_settings(), "x")
    c = App(work_dir=str(tmp_path / "w3"))
    c._preset_upload([{"name": "x.yaml", "content": text.encode()}])
    assert c.m_gmax.value == 1.7
    b._preset_delete()
    assert [t["name"] for t in presets.listing("local")] == ["shared set"]
