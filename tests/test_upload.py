"""Storing files in NOMAD: zips are processed in the background, and only one process runs per upload."""
import time

import pytest
from nomad_mock import TOKEN, MockNomad

from fitlarbed import nomad_hpc as nh


@pytest.fixture
def nomad(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    m = MockNomad()
    yield m
    m.server.shutdown()


def test_zip_and_parts_wait_for_the_process(nomad, tmp_path):
    (tmp_path / "a.txt").write_text("a"), (tmp_path / "big.npz").write_bytes(bytes(300000))
    log, nomad.busy = [], 3
    api = nh.Api(nomad.url, TOKEN, log=log.append)
    nh.push(api, "U1", [(str(tmp_path / "a.txt"), "code/a.txt"), (str(tmp_path / "big.npz"), "big.npz")], "jobs/x",
            chunk_mb=.1)
    f = nomad.uploads["U1"]
    assert f["jobs/x/code/a.txt"] == b"a" and sum(k.startswith("jobs/x/big.npz.part0") for k in f) == 3
    assert not any("wait_for_processing" in q for m, p, q in nomad.requests) and not any("400" in x for x in log)


def test_another_process_is_waited_for(nomad):
    log, nomad.running["U1"] = [], 9                         # more than the usual number of retries
    nh.Api(nomad.url, TOKEN, log=log.append).put("U1", "d", "a.txt", b"x")
    assert nomad.uploads["U1"]["d/a.txt"] == b"x" and "still processing" in log[0]


def test_refusal_is_reported_at_once(nomad):
    nomad.extra[("PUT", "uploads/U1/raw/d")] = lambda q, b: (400, {"detail": "`wait_for_processing` not possible"})
    with pytest.raises(nh.TransferError, match="wait_for_processing"):
        nh.Api(nomad.url, TOKEN).put("U1", "d", "a.zip", b"x")
    assert sum(m == "PUT" for m, p, q in nomad.requests) == 1


def test_failed_processing_is_reported(nomad):
    nomad.status = "FAILURE"
    with pytest.raises(nh.TransferError, match="could not process"):
        nh.Api(nomad.url, TOKEN).put("U1", "d", "a.txt", b"x")
