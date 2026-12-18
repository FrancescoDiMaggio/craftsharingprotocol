"""Unit tests for the isolated agent runner's Claude job: auth injection and
failure reporting.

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


# ---------------------------------------------------------------------------
# Failure reporting
# ---------------------------------------------------------------------------

_WARNING = "⚠ claude.ai connectors are disabled because --setting-sources is empty"
_AUTH_FAILURE = "Failed to authenticate. API Error: 401 OAuth token has expired"


@pytest.fixture
def _caller_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the credential store: these tests are about the child's exit."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "caller-configured")


@pytest.mark.usefixtures("_caller_auth")
def test_a_failed_run_reports_the_result_event_of_the_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    envelope = [
        {"type": "system", "subtype": "init"},
        {"type": "result", "subtype": "success", "is_error": True, "result": _AUTH_FAILURE, "api_error_status": 401},
    ]
    _fake_claude(monkeypatch, returncode=1, stdout=json.dumps(envelope), stderr=f"{_WARNING}\n")

    result = _run()

    assert result["exit"] == 1
    assert result["error"] == f"claude exited 1: {_AUTH_FAILURE} (api_error_status=401)"


@pytest.mark.usefixtures("_caller_auth")
def test_a_failed_run_reports_a_single_object_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    envelope = {"type": "result", "subtype": "success", "is_error": True, "result": _AUTH_FAILURE}
    _fake_claude(monkeypatch, returncode=1, stdout=json.dumps(envelope), stderr=f"{_WARNING}\n")

    assert _run()["error"] == f"claude exited 1: {_AUTH_FAILURE}"


@pytest.mark.usefixtures("_caller_auth")
def test_a_failed_run_without_an_envelope_skips_warnings_on_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch, returncode=2, stdout="", stderr=f"{_WARNING}\n\nerror: unknown option '--tools'\n")

    result = _run()

    assert result["exit"] == 2
    assert result["error"] == "error: unknown option '--tools'"


@pytest.mark.usefixtures("_caller_auth")
def test_a_failed_run_with_only_warnings_reports_the_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch, returncode=3, stdout="", stderr=f"{_WARNING}\n")

    assert _run()["error"] == "claude exited 3"


@pytest.mark.usefixtures("_caller_auth")
def test_a_successful_run_returns_the_parsed_result(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch)

    assert _run() == {"exit": 0, "result": {"ok": True}, "add_dirs": []}


@pytest.mark.usefixtures("_caller_auth")
def test_a_successful_run_without_a_result_event_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch, stdout=json.dumps([{"type": "system"}]))

    assert _run()["error"] == "no result event in claude JSON output"


# ---------------------------------------------------------------------------
# Chris Tyler's review scenarios (PR #31, 2026-12-17)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_caller_auth")
def test_exit_1_with_empty_json_reports_the_stderr_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch, returncode=1, stdout="{}", stderr="Error: could not load configuration\n")

    result = _run()

    assert result["exit"] == 1
    assert "could not load configuration" in result["error"]


@pytest.mark.usefixtures("_caller_auth")
def test_a_single_json_result_returns_its_result(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_claude(monkeypatch, stdout=json.dumps({"result": "Hello"}))

    assert _run() == {"exit": 0, "result": "Hello", "add_dirs": []}


@pytest.mark.usefixtures("_caller_auth")
def test_exit_0_with_is_error_and_errors_reports_the_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    envelope = {"type": "result", "is_error": True, "errors": ["Request timed out"]}
    _fake_claude(monkeypatch, stdout=json.dumps(envelope))

    result = _run()

    assert result["exit"] == 1
    assert "Request timed out" in result["error"]
