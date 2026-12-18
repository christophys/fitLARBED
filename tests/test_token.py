"""Which token the cluster gets: scoped personal token, app token, the user's own token, or a clear message."""
import base64
import json
import time

import pytest
from nomad_mock import TOKEN, MockNomad

from fitlarbed import nomad_hpc as nh

DENIED = (403, {"detail": "Missing scopes: [<Scope.TOKENS_CREATE: 'tokens:create'>]"})
PATS, APP = ("POST", "auth/pats"), ("GET", "auth/app_token")


@pytest.fixture
def nomad():
    m = MockNomad()
    yield m
    m.close() if hasattr(m, "close") else None


def jwt(hours):
    b = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + 3600 * hours}).encode()).decode().rstrip("=")
    return "e30." + b + ".x"


def test_personal_token_with_upload_scopes_only(nomad):
    seen = []

    def pats(q, body):
        seen.append(json.loads(body))
        return (200, {"raw_token": "PAT", "pat": {}}) if seen[-1]["expires_in_days"] <= 14 else (400, {"detail": "max 14"})
    nomad.extra[PATS] = pats
    assert nh.Api(nomad.url, TOKEN).job_token(30)[:2] == ("PAT", 14.0)
    assert seen[-1]["metadata"]["scopes"] == ["uploads:read", "uploads:write"]


def test_old_nomad_gives_app_token(nomad):
    nomad.extra[PATS] = lambda q, b: (404, {"detail": "Not Found"})
    assert nh.Api(nomad.url, TOKEN).job_token(30) == (TOKEN, 30.0, "app token")


def test_token_without_right_to_create_is_used_itself(nomad):
    nomad.extra[PATS] = nomad.extra[APP] = lambda q, b: DENIED
    assert nh.Api(nomad.url, TOKEN).job_token(30)[:2] == (TOKEN, None)


def test_short_login_gives_instructions(nomad, monkeypatch):
    a = nh.Api(nomad.url, jwt(1))

    def refuse(*x, **k):
        raise nh.TransferError("NOMAD refused the request (403): Missing scopes")
    monkeypatch.setattr(a, "request", refuse)
    with pytest.raises(nh.TransferError, match="uploads:write"):
        a.job_token(30)
    assert nh.token_days_left(jwt(48)) == pytest.approx(2, abs=.01)
