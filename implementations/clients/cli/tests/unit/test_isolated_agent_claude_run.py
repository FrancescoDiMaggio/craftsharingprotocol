"""Unit tests for the isolated agent runner's Claude job: auth injection.

Same deliberate exception to this directory's "exercise as subprocesses"
convention as test_isolated_agent_host_detection.py: what matters here is
the environment handed to the child `claude` and how its exit is reported,
which a fake `subprocess.run` captures directly. A real `claude` would need
a live login and network access.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from csp.providers.isolated_agent import runner

_AUTH_ENV = ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY")
_OAUTH_TOKEN = "sk-ant-oat01-stored"  # noqa: S105 -- placeholder, not a real token
_API_KEY = "sk-ant-api03-stored"
_SUCCESS = json.dumps([{"type": "system"}, {"type": "result", "subtype": "success", "result": '{"ok": true}'}])


@pytest.fixture(autouse=True)
def _no_inherited_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test sets the auth it wants. It never inherits the one running pytest."""
    for key in _AUTH_ENV:
        monkeypatch.delenv(key, raising=False)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _write_store(monkeypatch: pytest.MonkeyPatch, data: dict[str, Any]) -> None:
    """Serve *data* as the credential store, through the real Linux file read."""
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    creds = Path(runner.os.environ["CLAUDE_CONFIG_DIR"]) / ".credentials.json"
    creds.parent.mkdir(parents=True, exist_ok=True)
    creds.write_text(json.dumps(data))


def _fake_claude(
    monkeypatch: pytest.MonkeyPatch, *, returncode: int = 0, stdout: str = _SUCCESS, stderr: str = ""
) -> list[dict[str, str]]:
    """Replace the child `claude` and return the list its env is recorded in."""
    envs: list[dict[str, str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        envs.append(kwargs["env"])
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(runner, "_host_binary", lambda host: host)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    return envs


def _run(job: dict[str, Any] | None = None) -> dict[str, Any]:
    return runner._run_one_claude(job or {"prompt": "go"}, "haiku", "Read", "body", [], 5)


def _child_auth(env: dict[str, str]) -> dict[str, str]:
    return {key: env[key] for key in _AUTH_ENV if key in env}


# ---------------------------------------------------------------------------
# Auth injection
# ---------------------------------------------------------------------------


def test_an_expired_oauth_token_is_not_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_store(monkeypatch, {"claudeAiOauth": {"accessToken": _OAUTH_TOKEN, "expiresAt": _now_ms() - 1_000}})
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {}


def test_an_oauth_token_about_to_expire_is_not_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    expires_at = _now_ms() + runner._OAUTH_EXPIRY_MARGIN_MS // 2
    _write_store(monkeypatch, {"claudeAiOauth": {"accessToken": _OAUTH_TOKEN, "expiresAt": expires_at}})
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {}


def test_a_valid_oauth_token_is_injected_as_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_store(monkeypatch, {"claudeAiOauth": {"accessToken": _OAUTH_TOKEN, "expiresAt": _now_ms() + 3_600_000}})
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {"ANTHROPIC_AUTH_TOKEN": _OAUTH_TOKEN}


def test_an_oauth_token_without_an_expiry_is_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_store(monkeypatch, {"claudeAiOauth": {"accessToken": _OAUTH_TOKEN}})
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {"ANTHROPIC_AUTH_TOKEN": _OAUTH_TOKEN}


def test_a_stored_api_key_is_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_store(monkeypatch, {"claudeAiApiKey": {"apiKey": _API_KEY}})
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {"ANTHROPIC_API_KEY": _API_KEY}


@pytest.mark.parametrize("key", _AUTH_ENV)
def test_auth_already_in_the_environment_is_kept_and_the_store_is_not_read(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv(key, "caller-configured")
    monkeypatch.setattr(runner, "_read_raw_token", lambda: pytest.fail("the store must not be read"))
    envs = _fake_claude(monkeypatch)

    assert _run()["exit"] == 0
    assert _child_auth(envs[0]) == {key: "caller-configured"}


def test_an_unreadable_store_fails_the_job_before_launching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("claude must not launch"))

    result = _run()

    assert result["exit"] == 1
    assert result["error"].startswith("auth: credentials not found")
