"""
Run one or more isolated agent invocations in parallel, on whichever agent
host (Claude Code, Codex or Devin) is actually running this process.

Reads a jsonl manifest from stdin, a file (--jobs), or a positional MANIFEST
argument. Each line is one job. Runs jobs via ThreadPoolExecutor.

On Claude Code: shells out to `claude --print --output-format json
--setting-sources=`, which suppresses project/user settings files. Isolation
note: --setting-sources= prevents project and user settings files from
loading, but ~/.claude/CLAUDE.md is still visible to the subprocess. --bare was
explored as a path to fuller isolation (it skips plugins, hooks, and project
CLAUDE.md) but it also excludes the Write tool from subprocess tool sets, which
breaks agents such as clean that need to write files. --setting-sources=
is therefore the deepest isolation compatible with Write-capable agents.

On Devin: shells out to `devin -p --sandbox --config <scratch>`. Devin's CLI
has no per-invocation tool-grant flag (Claude's `--allowed-tools
Edit(/<path>)` equivalent), no `--system-prompt-file`, and no
`--output-format json` — see `_run_one_scratch` for how each gap is covered.
Every add_dir is copied into a scratch directory (the workspace root) before
the run and copied back after, so on-disk containment doesn't depend on
Devin's argument-scoping, which doesn't exist at that granularity.

On Codex: `codex exec` uses the same disposable copies, an isolated CODEX_HOME,
and the workspace-write sandbox. Only paths granted by Write/Edit are copied
back. Claude model aliases are not forwarded; Codex uses its default model.

`--sandbox` gives OS-level (Seatbelt/bwrap) enforcement of the workspace
boundary. Write/Edit tool calls run inside the CLI process rather than the
sandbox, so they need explicit `Write(<scratch>/**)`/`Edit(<scratch>/**)`
grants in the scratch config. Devin ignored those grants before 3000.11.
`test_devin_live.py::test_sandbox_honors_an_explicit_write_grant` guards the behavior.

Also verified live (this part still holds regardless of the sandbox
question): a write to a real location outside the workspace (e.g. $HOME) is
a different thing from a write to a *sibling* directory under system temp —
macOS Seatbelt profiles conventionally exempt the whole per-user temp tree
from app-specific scoping, which is why the agent workspace is deliberately
placed under the CSP workspace instead of system temp.

NOTE: The Claude Code path exists as a workaround until Anthropic provides a
supported way to run subagents in an isolated context (e.g. without inheriting
the parent session's CLAUDE.md, hooks, MCP servers, and memory). When that
capability is available natively, that half of this script should be replaced.

Usage:
    python -m csp.workflow.isolated_agent [MANIFEST] [--jobs <file>] [--concurrency N] [--timeout N]
    python -m csp.workflow.isolated_agent --detect-host   # print which host was detected, then exit
    python -m csp.workflow.isolated_agent --list-hosts    # print the known host->binary table as JSON, then exit

    Invoked with no input (interactive terminal): prints full usage including manifest schema.

Each stdout line (success): {"job":N,"exit":0,"result":{...},"add_dirs":[...]}
Each stdout line (failure): {"job":N,"exit":N,"error":"...","add_dirs":[...]}
Final stdout line:           {"summary":{"total":N,"passed":N,"failed":N}}
Exit: 0 if all passed, non-zero otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager
from importlib import resources
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Isolated operation procedures
# ---------------------------------------------------------------------------

_PACKAGE = "csp.providers.isolated_agent"
DEFAULT_TIMEOUT = 480

# Supplies a private working directory for one isolated run, removed when the run ends.
AgentWorkspace = Callable[[], AbstractContextManager[Path]]
_AGENT_NAME_RE = re.compile(r"^[a-z0-9-]+$")
# A procedure line that is exactly this marker is replaced by the named shared fragment.
_INCLUDE_RE = re.compile(r"^<!-- include: ([a-z0-9_]+\.md) -->\n", re.MULTILINE)

_OPERATIONS = {
    "audit": ("audit_procedure.md", "sonnet", ""),
    "clean": ("clean_procedure.md", "sonnet", "Read, Write, Grep, Glob"),
}


class AgentBodyError(Exception):
    """An isolated operation selects a procedure outside the allowed surface."""


def _resolve_procedure(name: object) -> str:
    """Read an isolated operation's procedure from the package's procedures resource directory."""
    if not isinstance(name, str) or not _AGENT_NAME_RE.match(name):
        raise AgentBodyError(f"invalid agent name: {name!r}")

    if name not in _OPERATIONS:
        raise AgentBodyError(f"unknown agent: {name!r} (available: {', '.join(sorted(_OPERATIONS))})")

    body = _read_procedure(_OPERATIONS[name][0])
    return _INCLUDE_RE.sub(lambda match: _read_procedure(match.group(1)), body)


def _read_procedure(filename: str) -> str:
    procedure = resources.files(_PACKAGE).joinpath("procedures", filename)
    try:
        body = procedure.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentBodyError(f"missing procedure: {filename}") from exc
    if not body.strip():
        raise AgentBodyError(f"empty procedure: {filename}")
    return body


def _split_tools(tools_raw: str) -> tuple[str, str]:
    """Return (base_tools, allowed_tools).

    base_tools:    bare names only, e.g. "Bash,Write"
    allowed_tools: tool grants preserving Bash(...) patterns
    """
    allowed = tools_raw.strip()
    base = []
    for part in allowed.split(","):
        name = re.sub(r"\(.*?\)", "", part.strip()).strip()
        if name:
            base.append(name)
    return ",".join(base), allowed


# ---------------------------------------------------------------------------
# Host detection
#
# See docs/plans/todo/2026-09-16-devin-write-side-support.md ("Decided: agent-
# host detection") for the original rationale. Tiers, first hit wins:
# $CSP_AGENT_HOST, AI_AGENT vendor prefix, host session markers, process
# ancestry, then an installed host. A caller that is not an agent host at all
# (an MCP server launched by a desktop client) sees none of the running-host
# signals and falls back to whichever supported host is installed.
# ---------------------------------------------------------------------------

_HOST_OVERRIDE_ENV = "CSP_AGENT_HOST"

# Host name -> the binary that host ships. Single source of truth for host
# dispatch; implementations/plugins/tests/hosts.py's HOSTS table is checked against
# this (via --list-hosts) rather than hand-duplicated, so the two can't drift.
_HOST_BINARIES: dict[str, str] = {
    "claude": "claude",
    "codex": "codex",
    "devin": "devin",
}

# AI_AGENT vendor prefix (the text before the first "_") -> host name. Claude
# Code sets AI_AGENT=claude-code_<version>_<agent|harness> on every
# subprocess it spawns, and its own logic only overwrites AI_AGENT if it is
# unset or already claude-code_/claude-code/-prefixed -- otherwise it
# preserves whatever foreign value is already there. That is a deliberately
# vendor-agnostic, nesting-safe convention: whoever is the outermost agent
# sets its own identity, and a future host that adopts the same convention is
# detected here for free, no code change. Devin sets
# AI_AGENT=devin_<version>_agent since 3000.11; older Devin builds fall
# through to tier 2 below.
_AI_AGENT_VENDORS: dict[str, str] = {
    "claude-code": "claude",
    "codex": "codex",
    "devin": "devin",
}


def _detect_host_from_ai_agent(env: dict[str, str] | None = None) -> str | None:
    ai_agent = (env if env is not None else os.environ).get("AI_AGENT", "")
    if not ai_agent:
        return None
    vendor = ai_agent.split("_", 1)[0]
    return _AI_AGENT_VENDORS.get(vendor)


def _detect_host_from_session(env: dict[str, str] | None = None) -> str | None:
    """The one host whose session markers are present, for hosts that leave AI_AGENT
    unset. Codex sets CODEX_THREAD_ID and no AI_AGENT. Markers from two hosts at once
    (one nested inside the other) are ambiguous, so they fall through."""
    source = env if env is not None else os.environ
    hosts = set()
    if source.get("CODEX_THREAD_ID", "").strip():
        hosts.add("codex")
    if source.get("CLAUDE_CODE_SESSION_ID", "").strip() or source.get("CLAUDECODE") == "1":
        hosts.add("claude")
    return hosts.pop() if len(hosts) == 1 else None


def _process_ancestry(max_depth: int = 12) -> list[str]:
    """Return ancestor executable names as `ps` reports them (often full
    paths on macOS, e.g. /opt/devin/bin/devin), nearest first, up to
    *max_depth*. Matching, including basenaming, is _detect_host_from_ancestry's
    job, not this function's -- this one only talks to the OS.

    Best-effort: stops and returns whatever was read so far on any failure
    (denied process introspection, `ps` missing, a sandboxed environment,
    reaching PID 1) rather than raising. An empty list is a valid "no signal"
    result to the caller, indistinguishable from "found nothing".
    """
    chain: list[str] = []
    pid = os.getpid()
    seen: set[int] = set()
    for _ in range(max_depth):
        try:
            pid = int(
                subprocess.run(  # noqa: S603
                    ["ps", "-o", "ppid=", "-p", str(pid)],  # noqa: S607
                    capture_output=True,
                    text=True,
                    timeout=5,
                ).stdout.strip()
            )
        except (OSError, subprocess.TimeoutExpired, ValueError):
            break
        if pid <= 1 or pid in seen:
            break
        seen.add(pid)
        try:
            comm = subprocess.run(  # noqa: S603
                ["ps", "-o", "comm=", "-p", str(pid)],  # noqa: S607
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            break
        if not comm:
            break
        chain.append(comm)
    return chain


def _detect_host_from_ancestry(ancestry: list[str] | None = None) -> str | None:
    """*ancestry* is injectable for tests; production callers always omit it.

    (Fabricating a real ancestor process named e.g. "devin" for a test is
    unreliable on macOS: a renamed copy of a system binary loses its code
    signature and gets killed before it runs. Injecting the ancestry list
    tests the matching logic without needing a real OS process at all.)
    """
    for name in ancestry if ancestry is not None else _process_ancestry():
        basename = os.path.basename(name)
        for host, binary in _HOST_BINARIES.items():
            if basename == binary:
                return host
    return None


def _detect_host_from_override(env: dict[str, str] | None = None) -> str | None:
    """An explicit $CSP_AGENT_HOST. An unknown value is an error, not a miss:
    someone who set it meant it, and silently falling through to another tier
    would run a different host than they asked for."""
    value = (env if env is not None else os.environ).get(_HOST_OVERRIDE_ENV, "").strip()
    if not value:
        return None
    if value not in _HOST_BINARIES:
        raise RuntimeError(
            f"Unsupported agent host {value!r} in {_HOST_OVERRIDE_ENV}. Supported hosts: {', '.join(_HOST_BINARIES)}"
        )
    return value


def _search_path(env: dict[str, str] | None = None) -> str:
    """$PATH plus the usual install dirs. An MCP server is often launched by a
    GUI client with a minimal PATH that lacks them."""
    path = (env if env is not None else os.environ).get("PATH", "")
    home = Path.home()
    extra = [home / ".local" / "bin", home / ".claude" / "local", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    return os.pathsep.join([p for p in [path, *map(str, extra)] if p])


def _host_binary(host: str) -> str:
    """Path to *host*'s binary if it can be found, else the bare name."""
    binary = _HOST_BINARIES[host]
    return shutil.which(binary, path=_search_path()) or binary


def detect_host(ancestry: list[str] | None = None) -> str:
    """Return which agent host to run: 'claude', 'codex' or 'devin'.

    Best effort, first hit wins. The running host comes first: $CSP_AGENT_HOST,
    the AI_AGENT vendor prefix, host session markers, then the process ancestry.
    Without one, any installed supported host. Raises RuntimeError when none is
    found, rather than guessing a binary that is not there.
    """
    return (
        _detect_host_from_override()
        or _detect_host_from_ai_agent()
        or _detect_host_from_session()
        or _detect_host_from_ancestry(ancestry)
        or _detect_host_from_installed()
        or _fail_host_detection()
    )


def _detect_host_from_installed(env: dict[str, str] | None = None) -> str | None:
    """The first supported host installed, in ``_HOST_BINARIES`` order. Installed
    is not signed in: an unauthenticated host fails when it runs."""
    path = _search_path(env)
    return next((host for host, binary in _HOST_BINARIES.items() if shutil.which(binary, path=path)), None)


def _fail_host_detection() -> str:
    raise RuntimeError(
        f"No supported agent host is running or installed. Install one of {', '.join(_HOST_BINARIES)}, "
        f"or set {_HOST_OVERRIDE_ENV} to choose one."
    )


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


# An OAuth token this close to expiry is treated as expired: the child keeps
# using the injected token for the whole job, so one that is about to lapse
# would fail with 401 partway through.
_OAUTH_EXPIRY_MARGIN_MS = 60_000


def _read_raw_token() -> tuple[str, int | None]:
    """Read the raw credential token from the platform credential store.

    Returns (token, expires_at_ms). expires_at_ms is the OAuth token's
    ``expiresAt`` (milliseconds since the epoch), or None when the store
    records no expiry (API keys, or OAuth entries without the field).
    """
    if platform.system() == "Darwin":
        proc = subprocess.run(  # noqa: S603,S607
            ["/usr/bin/security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"keychain read failed: {proc.stderr.strip()}")
        data = json.loads(proc.stdout.strip())
        if isinstance(data, str):
            data = json.loads(data)
    else:
        config_dir = os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude"))
        creds_path = Path(config_dir) / ".credentials.json"
        try:
            data = json.loads(creds_path.read_text())
        except FileNotFoundError as exc:
            raise RuntimeError(f"credentials not found: {creds_path}") from exc

    # Try OAuth token first, fall back to API key credentials.
    oauth = data.get("claudeAiOauth") or {}
    if token := oauth.get("accessToken", ""):
        expires_at = oauth.get("expiresAt")
        return token, expires_at if isinstance(expires_at, int) and not isinstance(expires_at, bool) else None
    if token := (data.get("claudeAiApiKey") or {}).get("apiKey", ""):
        return token, None
    raise RuntimeError("no usable credentials found in credential store")


def _read_auth_from_store() -> tuple[str, str] | None:
    """Return (env_var_name, token) from the platform credential store.

    Re-read on each job so long-running batches pick up refreshed tokens.
    OAuth tokens (sk-ant-oat01-) go via ANTHROPIC_AUTH_TOKEN (Bearer).
    API keys (sk-ant-api03-) go via ANTHROPIC_API_KEY (X-Api-Key).

    Returns None when the stored OAuth token has expired (or expires within
    _OAUTH_EXPIRY_MARGIN_MS). Injecting it would pin the child to a dead
    token and fail with 401; left alone, the child reads its own login from
    the same store and refreshes it.
    """
    token, expires_at_ms = _read_raw_token()
    if expires_at_ms is not None and expires_at_ms <= time.time() * 1000 + _OAUTH_EXPIRY_MARGIN_MS:
        return None
    if token.startswith("sk-ant-oat"):
        return "ANTHROPIC_AUTH_TOKEN", token
    return "ANTHROPIC_API_KEY", token


# ---------------------------------------------------------------------------
# Single job runner
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> tuple[str, bool]:
    """Return (candidate, parsed_ok). Strips ANSI, tries fence strip, then a
    JSON-aware scan for objects.

    Agents should return bare JSON, but may wrap it in a code fence or
    precede it with prose. Shared by both hosts, but the two differ sharply
    in how noisy the surrounding text gets: Claude's result text comes out
    of a structured JSON envelope (short, just the agent's own message);
    Devin has no structured envelope at all, so its entire raw CLI stdout
    goes through this same extraction -- startup banner ("Welcome to Devin
    CLI!"), login confirmation, narration, and ANSI color/bold escape codes
    all included, verified live.

    That noise is why this decodes a JSON object at each "{" and keeps the
    *last top-level object that parses*. A real Devin session has several
    brace pairs (banner text alone can contain one by coincidence). The
    decoder reads strings itself, so braces and escaped quotes inside a
    finding's text do not end an object early. An object nested in a decoded
    one is skipped with it. Anything that merely looks brace-shaped fails to
    decode and is ignored.
    """
    stripped = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).strip()
    # 1. Entire response is a code fence.
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", stripped, re.DOTALL)
    if m:
        return m.group(1).strip(), True
    # 2. Decode an object at each "{"; keep the last top-level one.
    decoder = json.JSONDecoder()
    best: str | None = None
    start = stripped.find("{")
    while start != -1:
        try:
            _, end = decoder.raw_decode(stripped, start)
        except json.JSONDecodeError:
            start = stripped.find("{", start + 1)
            continue
        best = stripped[start:end]
        start = stripped.find("{", end)
    if best is not None:
        return best, True
    return stripped, False


def run_one(
    job: dict,
    timeout: int,
    agent_workspace: AgentWorkspace,
) -> dict:
    """Run one isolated operation on the detected host."""
    add_dirs: list[str] = job.get("add_dirs", [])

    try:
        body = _resolve_procedure(job.get("agent"))
        _, model, tools_raw = _OPERATIONS[job["agent"]]
    except (AgentBodyError, ValueError) as exc:
        return {"exit": 1, "error": f"agent body: {exc}", "add_dirs": add_dirs}

    try:
        host = detect_host()
    except RuntimeError as exc:
        return {"exit": 1, "error": str(exc), "add_dirs": add_dirs}

    if host in ("codex", "devin"):
        return _run_one_scratch(
            job, model, tools_raw, body, add_dirs, timeout, host=host, agent_workspace=agent_workspace
        )
    if host == "claude":
        return _run_one_claude(job, model, tools_raw, body, add_dirs, timeout)
    return {"exit": 1, "error": f"Unsupported agent host {host!r}", "add_dirs": add_dirs}


def _result_event(data: object) -> dict | None:
    """Reduce parsed `claude --print --output-format json` output to its result event.

    The CLI prints a JSON array of stream events (system/assistant/...)
    terminated by a single {"type": "result", ...} object (subtype, is_error,
    result, api_error_status); older CLIs printed that result object directly.
    Accept both. Returns None when there is no result event.
    """
    if isinstance(data, list):
        return next((m for m in reversed(data) if isinstance(m, dict) and m.get("type") == "result"), None)
    # A bare object counts as the result event only when it carries one:
    # an empty {} (or any object without a result) is no explanation at all,
    # and callers fall back to stderr for the real cause.
    if isinstance(data, dict) and (data.get("type") == "result" or "result" in data):
        return data
    return None


def _event_error_detail(event: dict) -> str:
    """The human-readable failure detail of a result event, or "" if it has none.

    The ``errors`` list wins: it is where the CLI puts the messages for a
    failed result (e.g. a request timeout), including on exit 0 with
    ``is_error`` set. The ``result`` text is the fallback (it carries the
    API error on a failed call).
    """
    errors = event.get("errors")
    if isinstance(errors, list):
        messages = [str(e).strip() for e in errors if str(e).strip()]
        if messages:
            return "; ".join(messages)
    return str(event.get("result") or "").strip()


def _claude_failure(proc: subprocess.CompletedProcess[str]) -> str:
    """Describe a non-zero `claude` exit.

    The CLI still prints its result envelope on stdout when an API call fails,
    and that envelope carries the real cause (e.g. a 401). stderr usually
    opens with unrelated "⚠" warnings, so it is only the fallback, and those
    warning lines are skipped.
    """
    try:
        event = _result_event(json.loads(proc.stdout or ""))
    except json.JSONDecodeError:
        event = None
    if event is not None:
        detail = _event_error_detail(event)
        if detail:
            status = event.get("api_error_status")
            suffix = f" (api_error_status={status})" if status is not None else ""
            return f"claude exited {proc.returncode}: {detail}{suffix}"
        # A result event with no errors and no result text explains nothing:
        # fall through to stderr, where the CLI wrote the actual error.

    stderr_lines = [line.strip() for line in (proc.stderr or "").splitlines()]
    stdout_lines = [line.strip() for line in (proc.stdout or "").splitlines()]
    for line in (*stderr_lines, *stdout_lines):
        if line and not line.startswith("⚠"):
            return line
    return f"claude exited {proc.returncode}"


def _run_one_claude(
    job: dict,
    model: str,
    tools_raw: str,
    body: str,
    add_dirs: list[str],
    timeout: int,
) -> dict:
    base_tools, allowed_tools = _split_tools(tools_raw)

    # Job-level allowed_tools overrides the operation default, letting the
    # caller scope permissions to exact paths (e.g. Write(<path>/<file>)).
    effective_allowed_tools = job.get("allowed_tools") or allowed_tools

    # Inject auth only when the caller hasn't already configured it.
    # Respects existing ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN (e.g. Bedrock,
    # Vertex, Console API key users, or enterprise gateway setups).
    # An expired stored OAuth token is not injected: the child then uses its
    # own login, which refreshes the token itself.
    subprocess_env = dict(os.environ)
    if "ANTHROPIC_AUTH_TOKEN" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ:
        try:
            auth = _read_auth_from_store()
        except Exception as exc:  # noqa: BLE001
            return {"exit": 1, "error": f"auth: {exc}", "add_dirs": add_dirs}
        if auth is not None:
            auth_var, auth_token = auth
            subprocess_env[auth_var] = auth_token

    sysprompt = tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, prefix="agent-sysprompt-")
    try:
        sysprompt.write(body)
        sysprompt.flush()
        sysprompt.close()

        add_dir_args: list[str] = []
        for d in add_dirs:
            add_dir_args += ["--add-dir", d]

        cmd = [
            _host_binary("claude"),
            "--print",
            "--output-format",
            "json",
            "--setting-sources=",
            "--system-prompt-file",
            sysprompt.name,
            "--model",
            model,
            "--tools",
            base_tools,
            *(["--allowed-tools", effective_allowed_tools] if effective_allowed_tools else []),
            "--permission-mode",
            "dontAsk",
            *add_dir_args,
        ]

        try:
            proc = subprocess.run(  # noqa: S603
                cmd,
                input=job.get("prompt", ""),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=subprocess_env,
            )
        except subprocess.TimeoutExpired:
            return {"exit": 124, "error": "timeout", "add_dirs": add_dirs}
        except FileNotFoundError:
            return {"exit": 1, "error": "claude CLI not found in PATH", "add_dirs": add_dirs}

    finally:
        os.unlink(sysprompt.name)

    if proc.returncode != 0:
        return {"exit": proc.returncode, "error": _claude_failure(proc), "add_dirs": add_dirs}

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"exit": 1, "error": f"failed to parse claude output: {exc}", "add_dirs": add_dirs}

    if not isinstance(data, (list, dict)):
        return {"exit": 1, "error": f"unexpected claude output type: {type(data).__name__}", "add_dirs": add_dirs}
    data = _result_event(data)
    if data is None:
        return {"exit": 1, "error": "no result event in claude JSON output", "add_dirs": add_dirs}

    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        # Exit 0 is not success when the result itself is marked failed:
        # surface its errors (or result text), not just the flags.
        detail = _event_error_detail(data)
        error = (
            f"agent error: {detail}"
            if detail
            else f"agent error: subtype={data.get('subtype')!r} is_error={data.get('is_error')!r}"
        )
        return {"exit": 1, "error": error, "add_dirs": add_dirs}

    result_text = data.get("result", "")
    candidate, _found = _extract_json(result_text)
    try:
        result = json.loads(candidate)
    except json.JSONDecodeError:
        result = result_text  # return raw string if not JSON

    return {"exit": 0, "result": result, "add_dirs": add_dirs}


def _devin_exec_grants(tools_raw: str) -> list[str]:
    """Translate operation tools into Devin permission-allow entries.

    Only exec is translated here. The Write/Edit grants are scoped to the
    scratch directory, which only `_run_one_scratch` knows.

    A bare "exec" token (the host-neutral capability name AGENTS.md's own
    convention uses for Claude's Bash) grants the tool broadly, matching
    how it's declared. A scoped `Bash(<cmd>)` entry translates to
    `Exec(<prefix>)`, stripping a trailing glob to its fixed prefix.
    Devin has no equivalent for a middle glob, which would require a shorter
    prefix.
    """
    grants: list[str] = []
    for part in tools_raw.split(","):
        part = part.strip()
        if part == "exec":
            grants.append("exec")
        elif part.startswith("Bash(") and part.endswith(")"):
            cmd = part[len("Bash(") : -1].rstrip("*").strip()
            if cmd:
                grants.append(f"Exec({cmd})")
    return grants


def _run_one_scratch(
    job: dict,
    model: str,
    tools_raw: str,
    body: str,
    add_dirs: list[str],
    timeout: int,
    *,
    host: str,
    agent_workspace: AgentWorkspace,
) -> dict:
    """Run one job in a disposable workspace on Devin or Codex.

    Gaps relative to the Claude path, each handled here rather than
    left implicit (see the module docstring and the plan doc's D3/D4):

    - No per-invocation tool-grant flag (Claude's ``--allowed-tools
      Edit(/<path>)``). Every add_dir is copied into a scratch directory
      that becomes the workspace root, run with ``--sandbox`` and a
      scratch ``--config`` granting exec per ``_devin_exec_grants`` and
      Write/Edit within the scratch directory, then copied back. Containment is "this
      throwaway copy is the whole blast radius", not "exactly this one
      file" -- a different shape than Claude's grant, not a literal port
      of it.
    - ``--sandbox`` enforces the workspace boundary at the OS level
      (Seatbelt/bwrap). Write/Edit tool calls run inside the CLI process,
      not the sandbox, so the scratch config grants ``Write(<scratch>/**)``
      and ``Edit(<scratch>/**)``. Devin ignored those grants before 3000.11.
      ``test_devin_live.py``'s
      ``test_sandbox_honors_an_explicit_write_grant`` guards the behavior.
      An unmatched action still prompts, which non-interactive ``-p`` mode
      rejects rather than silently allowing.
    - No ``--system-prompt-file``. The agent body is folded into the user
      prompt as a preamble instead.
    - No ``--output-format json``. The agent's entire stdout is treated as
      the result text and run through the same ``_extract_json`` the Claude
      path applies to its structured result field.
    """
    prompt = job.get("prompt", "")

    with agent_workspace() as scratch:
        path_map: dict[str, Path] = {}
        try:
            for raw_dir in add_dirs:
                src = Path(raw_dir)
                if host == "codex" and (src.is_symlink() or any(path.is_symlink() for path in src.rglob("*"))):
                    raise ValueError("Codex inputs must not contain symlinks")
                dest = scratch / src.name
                if dest.exists():
                    # Two add_dirs sharing a basename would otherwise clobber
                    # one into the other.
                    dest = scratch / f"{src.name}_{len(path_map)}"
                shutil.copytree(src, dest)
                path_map[str(src)] = dest
                prompt = prompt.replace(str(src), str(dest))
        except (OSError, ValueError) as exc:
            return {"exit": 1, "error": f"scratch copy failed: {exc}", "add_dirs": add_dirs}

        outputs: dict[str, Path] = {}
        for raw_file in _granted_files_outside(job.get("allowed_tools", ""), add_dirs):
            dest_file = scratch / ".outputs" / f"{len(outputs)}_{Path(raw_file).name}"
            dest_file.parent.mkdir(exist_ok=True)
            outputs[raw_file] = dest_file
            prompt = prompt.replace(raw_file, str(dest_file))

        subprocess_env = None
        if host == "codex":
            home = scratch / ".codex-home"
            home.mkdir(mode=0o700)
            auth = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
            if auth.is_file():
                target = home / "auth.json"
                target.touch(mode=0o600)
                target.write_bytes(auth.read_bytes())
            subprocess_env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("CLAUDE")
                and key != "AI_AGENT"
                and (not key.startswith("CODEX_") or key == "CODEX_API_KEY")
            }
            subprocess_env["CODEX_HOME"] = str(home)
            base_tools, _ = _split_tools(tools_raw)
            shell = bool(set(base_tools.split(",")) & {"Read", "Grep", "Glob", "Bash", "exec", "Search"})
            cmd = [
                _host_binary("codex"),
                "exec",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--ephemeral",
                "--sandbox",
                "workspace-write",
                "-c",
                'cli_auth_credentials_store="file"',
                "-c",
                f"features.shell_tool={str(shell).lower()}",
                "-c",
                "features.multi_agent=false",
                "-c",
                'web_search="disabled"',
                "-c",
                f"developer_instructions={json.dumps(body)}",
                "--",
                "Use apply_patch for Write/Edit capabilities. Work only in this disposable workspace.\n" + prompt,
            ]
        elif host == "devin":
            cfg_path = scratch / ".devin_agent_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "permissions": {
                            "allow": [*_devin_exec_grants(tools_raw), f"Write({scratch}/**)", f"Edit({scratch}/**)"],
                            "deny": [],
                        },
                    }
                )
            )

            cmd = [
                _host_binary("devin"),
                "--config",
                str(cfg_path),
                "--sandbox",
                "--respect-workspace-trust",
                "false",
                "--model",
                model,
                "-p",
                f"{body}\n\n---\n\n{prompt}",
            ]
        else:
            return {"exit": 1, "error": f"Unsupported agent host {host!r}", "add_dirs": add_dirs}
        try:
            proc = subprocess.run(  # noqa: S603,S607
                cmd,
                cwd=str(scratch),
                env=subprocess_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"exit": 124, "error": "timeout", "add_dirs": add_dirs}
        except FileNotFoundError:
            return {"exit": 1, "error": f"{host} CLI not found in PATH", "add_dirs": add_dirs}

        # A rejected tool call is not a nonzero exit -- it's a warning on
        # stderr, and the turn just ends with nothing else. That silence is
        # exactly what made the --sandbox bug above look like a parsing
        # failure at first. Surface it as an explicit error rather than
        # falling through to "no JSON found, return raw stdout" again.
        if "rejected a tool call that requires confirmation" in proc.stderr:
            return {
                "exit": 1,
                "error": f"devin rejected a tool call (needs a permission grant): {proc.stderr.strip()[:500]}",
                "add_dirs": add_dirs,
            }

        # Copy back regardless of exit code: a partially-written sidecar
        # should be visible to the caller's own checks (e.g. audit_craft's
        # sidecar-vs-response cross-check), not silently discarded with the
        # scratch dir.
        if host == "codex":
            try:
                _copy_codex_outputs(job.get("allowed_tools") or tools_raw, path_map, outputs, scratch)
            except (OSError, ValueError) as exc:
                return {"exit": 1, "error": f"scratch copy-back failed: {exc}", "add_dirs": add_dirs}
        for src_str, dest in path_map.items() if host == "devin" else []:
            try:
                shutil.copytree(dest, src_str, dirs_exist_ok=True)
            except OSError as exc:
                return {"exit": 1, "error": f"scratch copy-back failed: {exc}", "add_dirs": add_dirs}
        for original_file, dest_file in outputs.items() if host == "devin" else []:
            if dest_file.is_file():
                try:
                    shutil.copyfile(dest_file, original_file)
                except OSError as exc:
                    return {"exit": 1, "error": f"scratch copy-back failed: {exc}", "add_dirs": add_dirs}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {
            "exit": proc.returncode,
            "error": err[0] if err else f"{host} exited {proc.returncode}",
            "add_dirs": add_dirs,
        }

    if host == "codex" and not proc.stdout.strip():
        return {"exit": 1, "error": "codex returned no result", "add_dirs": add_dirs}
    candidate, _found = _extract_json(proc.stdout)
    try:
        result = json.loads(candidate)
    except json.JSONDecodeError:
        result = proc.stdout.strip()
    else:
        # The prompt only ever showed the agent scratch paths (path_map's
        # values), so any path the agent echoes back in its structured
        # response, such as one quoted in an audit message, comes back
        # scratch-relative too. Rewrite it back, the mirror image of the
        # prompt rewrite above, so the response is comparable to what a
        # Claude agent (which never saw a rewritten path) would have returned.
        reverse_map = {str(dest): original for original, dest in {**path_map, **outputs}.items()}
        result = _rewrite_paths(result, reverse_map)

    return {"exit": 0, "result": result, "add_dirs": add_dirs}


def _copy_codex_outputs(
    allowed_tools: str, directories: dict[str, Path], outputs: dict[str, Path], scratch: Path
) -> None:
    """Copy only explicitly writable paths, never the audit's read-only craft input."""
    grants: list[tuple[Path, Path]] = []
    for part in allowed_tools.split(","):
        part = part.strip()
        if part in ("Write", "Edit"):
            grants.extend((Path(original), copied) for original, copied in directories.items())
            continue
        match = re.fullmatch(r"(?:Write|Edit)\(/(/[^)]+)\)", part)
        if not match:
            continue
        raw = match[1].removesuffix("/**")
        if "*" in raw or "?" in raw:
            raise ValueError(f"unsupported Codex write grant: {part}")
        original = Path(raw)
        if raw in outputs:
            grants.append((original, outputs[raw]))
            continue
        for root, copied in directories.items():
            if original.is_relative_to(root):
                grants.append((original, copied / original.relative_to(root)))
                break
    for original, copied in grants:
        if not copied.exists():
            continue
        if not copied.resolve().is_relative_to(scratch.resolve()) or copied.is_symlink():
            raise ValueError("output escapes the disposable workspace")
        if copied.is_dir():
            if any(path.is_symlink() for path in copied.rglob("*")):
                raise ValueError("directory output contains a symlink")
            shutil.copytree(copied, original, dirs_exist_ok=True)
        else:
            shutil.copyfile(copied, original)


_EDIT_FILE_GRANT = re.compile(r"Edit\(/(/[^)*]+)\)")


def _granted_files_outside(allowed_tools: str, add_dirs: list[str]) -> list[str]:
    """Absolute files the job's ``Edit(//path)`` grants allow writing that no
    add_dir already covers. Claude gets them as-is; Devin's workspace is a
    scratch copy, so each one needs a scratch stand-in (see _run_one_scratch)."""
    roots = [str(Path(d)) for d in add_dirs]
    found: list[str] = []
    for raw in _EDIT_FILE_GRANT.findall(allowed_tools or ""):
        if raw not in found and not any(raw == r or raw.startswith(r + os.sep) for r in roots):
            found.append(raw)
    return found


def _rewrite_paths(value: object, reverse_map: dict[str, str]) -> object:
    """Recursively rewrite string values with a scratch-path prefix back to
    the corresponding original path. See the call site above for why."""
    if isinstance(value, str):
        for scratch, original in reverse_map.items():
            if value == scratch:
                return original
            if value.startswith(scratch + os.sep):
                return original + value[len(scratch) :]
        return value
    if isinstance(value, dict):
        return {k: _rewrite_paths(v, reverse_map) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(v, reverse_map) for v in value]
    return value


class IsolatedAgentError(RuntimeError):
    """The isolated agent did not return a result."""


def run_operation(
    operation: str,
    *,
    add_dirs: list[str],
    prompt: str,
    agent_workspace: AgentWorkspace,
    allowed_tools: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Any:
    """Run one isolated operation (``audit`` or ``clean``) and return the agent's result.

    Raises ``IsolatedAgentError`` with the failure detail when no result comes back.
    """
    job: dict[str, Any] = {"agent": operation, "add_dirs": add_dirs, "prompt": prompt}
    if allowed_tools:
        job["allowed_tools"] = allowed_tools
    outcome = run_one(job, timeout, agent_workspace)
    if outcome["exit"] != 0:
        raise IsolatedAgentError(str(outcome.get("error") or f"isolated {operation} agent failed"))
    return outcome.get("result")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


_SCHEMA = """\
jsonl manifest — one JSON object per line, one job per line:

  {
    "agent":         "audit",                          # required: audit or clean
    "add_dirs":      ["/path/to/dir", ...],            # required: directories to expose to the agent
    "prompt":        "craft_path: /path/to/craft",     # required: key: value context for the agent
    "allowed_tools": "Write(/path/to/dir/output.yml)"  # optional: overrides operation tools
  }

Prompt examples by agent:
  audit:                  "craft_path: <path>"
  clean:                  "craft_path: <path>\\ndestinations: [{...}]"
"""


def main(argv: list[str] | None = None, *, agent_workspace: AgentWorkspace) -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated agent invocations from a jsonl manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_SCHEMA,
    )
    parser.add_argument(
        "manifest",
        nargs="?",
        metavar="MANIFEST",
        help="JSONL manifest as a string (one JSON object per line). Reads from --jobs or stdin if omitted.",
    )
    parser.add_argument("--jobs", metavar="FILE", help="jsonl manifest file. Reads from stdin if omitted.")
    parser.add_argument("--concurrency", type=int, default=6, help="Max parallel jobs (default: 6).")
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="Per-job timeout in seconds (default: 480)."
    )
    parser.add_argument(
        "--detect-host",
        action="store_true",
        help="Print which agent host was detected ('claude', 'codex' or 'devin') and exit. For diagnostics and tests.",
    )
    parser.add_argument(
        "--list-hosts",
        action="store_true",
        help="Print the known host->binary table as JSON and exit. For diagnostics and tests.",
    )
    args = parser.parse_args(argv)

    if args.list_hosts:
        print(json.dumps(_HOST_BINARIES))
        sys.exit(0)

    if args.detect_host:
        try:
            print(detect_host())
        except RuntimeError as exc:
            print(f"isolated-agent: {exc}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)

    # Read manifest from positional arg, file, or stdin.
    jobs: list[dict] = []
    if args.manifest is not None:
        for line in args.manifest.splitlines():
            line = line.strip()
            if line:
                try:
                    jobs.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    print(f"isolated-agent: invalid manifest line: {exc}", file=sys.stderr)
                    sys.exit(1)
    else:
        if args.jobs:
            source = open(args.jobs)  # noqa: SIM115
        elif sys.stdin.isatty():
            parser.print_help()
            sys.exit(0)
        else:
            source = sys.stdin

        for line in source:
            line = line.strip()
            if line:
                try:
                    jobs.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    print(f"isolated-agent: invalid manifest line: {exc}", file=sys.stderr)
                    sys.exit(1)

        if args.jobs:
            source.close()

    if not jobs:
        print("isolated-agent: empty manifest", file=sys.stderr)
        sys.exit(64)

    # Validate all operations before starting any isolated process.
    for job in jobs:
        if "agent" not in job:
            print(f"isolated-agent: missing 'agent' field in job: {job}", file=sys.stderr)
            sys.exit(1)
        name = job["agent"]
        if not isinstance(name, str):
            print(f"isolated-agent: invalid agent name: {name!r}", file=sys.stderr)
            sys.exit(1)
        try:
            _resolve_procedure(name)
        except AgentBodyError as exc:
            print(f"isolated-agent: {exc}", file=sys.stderr)
            sys.exit(1)

    failed = 0
    completed = 0
    total = len(jobs)
    concurrency = min(total, args.concurrency)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_idx = {pool.submit(run_one, job, args.timeout, agent_workspace): i for i, job in enumerate(jobs)}
        for future in as_completed(future_to_idx):
            i = future_to_idx[future]
            try:
                res = future.result()
            except Exception as exc:  # noqa: BLE001
                res = {"exit": 1, "error": str(exc), "add_dirs": jobs[i].get("add_dirs", [])}

            res["job"] = i
            if res["exit"] != 0:
                failed += 1
            completed += 1

            print(json.dumps(res), flush=True)
            print(
                json.dumps({"status": "progress", "completed": completed, "total": total}),
                flush=True,
            )

    print(
        json.dumps({"summary": {"total": total, "passed": total - failed, "failed": failed}}),
        flush=True,
    )

    sys.exit(1 if failed else 0)
