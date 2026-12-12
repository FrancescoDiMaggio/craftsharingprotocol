"""Shared live-session helpers for both agent hosts (Claude Code and Devin).

test_devin_live.py had all of this first, host-specific and private. This
module generalizes it behind one API so test_live_telemetry.py and
test_claude_live.py can drive either host without duplicating the isolation
recipe. test_devin_live.py now imports from here instead of defining its own
copies; nothing about its test bodies changed, only where the helpers live.

Claude's isolation recipe (``isolated_env``, ``session``) is new. It follows
the pattern already proven in this repo rather than guessing from scratch:

- ``scripts/csp_scratch.sh`` established, empirically, that a fresh
  ``CLAUDE_CONFIG_DIR`` starts logged out (the OS keychain item itself is not
  scoped to it, but ``claude`` only reads a *config-dir-local*
  ``.credentials.json``-equivalent) and that reinstalling the plugin per
  ``CLAUDE_CONFIG_DIR`` never touches the real ``~/.claude`` -- so a fresh
  ``CLAUDE_CONFIG_DIR`` alone isolates plugin state.
- ``implementations/clients/cli/src/csp/providers/isolated_agent/runner.py``'s ``_read_raw_token``/
  ``_read_auth_from_store`` established the keychain/``.credentials.json``
  read that recovers a login for an otherwise-logged-out invocation.

Confirmed empirically (2026-09-25, against a real ``claude`` process, via the
now-deleted ``spike_claude_isolation.py``): a fresh, isolated
``CLAUDE_CONFIG_DIR`` plus the keychain-token injection above produces a
working, logged-in ``claude --print`` call; ``--plugin-dir`` loads exactly
the dev checkout and fires SessionStart exactly once (no real install
leaked in); ``--settings <file>`` does compose with ``--setting-sources
""`` -- a ``Bash``-matcher ``PreToolUse`` hook from ``--settings`` fired
correctly, with the expected ``session_id``/``transcript_path``/``cwd``/
``permission_mode`` fields on stdin; and ``--permission-mode acceptEdits``
plus a narrow ``--allowed-tools`` let an in-scope ``Write`` through with no
prompt. The one matcher this did NOT exercise is ``"Agent"`` (subagent
spawning) -- that gets its first live check from
``test_claude_live.py::test_a_skill_can_spawn_the_csp_extract_agent``.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from csp.providers.isolated_agent.runner import _read_auth_from_store

from hosts import HOSTS, Host, require

CLAUDE = HOSTS["claude"]
DEVIN = HOSTS["devin"]
CLAUDE_DEFAULT_ALLOWED_TOOLS = "Bash,Read,Write,Edit,Agent,Skill"

REPO_ROOT = Path(__file__).resolve().parents[3]
PLUGIN_ROOT = REPO_ROOT / "implementations/plugins/csp"
RUNNER = [sys.executable, "-m", "csp.workflow.isolated_agent"]
# This worktree's own editable csp-cli install. A live session's `csp craft
# render`/`csp init plugin --check` calls resolve `csp` through the invoking
# shell's ambient PATH -- confirmed live: on a machine with a stale, unrelated
# `csp` on PATH (a `uv tool install`, pointing at a different worktree, not
# this one), `craft render` executed and produced correct output, but its own
# cli_command telemetry never got recorded at all (reproduced outside any
# agent host entirely -- see live_sessions.py's own history for the repro).
# Prepending this dir guarantees the session actually exercises *this*
# checkout's csp, matching the isolation this whole module exists for.
CSP_CLI_BIN_DIR = REPO_ROOT / "implementations/clients/cli" / ".venv" / "bin"

SESSION_TIMEOUT = 300
# audit.py's own subprocess.run budgets 500s for the isolated agent runner; the
# outer csp invocation (or a direct run_manifest call) needs headroom on top
# of that.
AUDIT_TIMEOUT = 600

# A tool set broad enough for the telemetry session's four scripted steps
# (a Bash command, two Reads) plus native subagent spawning. Individual
# tests narrow this with their own `allowed_tools=` where the point of the
# test is the restriction itself.


# ---------------------------------------------------------------------------
# Isolation: env vars
# ---------------------------------------------------------------------------


def _isolated_devin_env(base: Path) -> dict[str, str]:
    """XDG_CONFIG_HOME/XDG_DATA_HOME under *base*, isolating Devin's plugin
    state entirely from the real machine.

    Confirmed empirically (not documentation): neither `--config` nor a
    fresh default location isolates plugin registration on its own --
    plugin state lives entirely under `$XDG_DATA_HOME/devin/cli/plugins`,
    shared globally with anything else installed on the real machine, e.g.
    another worktree's checkout of this very plugin. That collision is
    exactly what made Devin's own `run_subagent` tool fail outright with
    an ambiguous-name error the first time these tests ran for real --
    detection-and-warn would only have explained the failure, not
    prevented it; a test should not depend on or mutate a real machine's
    global state at all.

    The real `credentials.toml` is copied in once so the isolated
    invocation is still logged in without an interactive `devin auth
    login` -- that one file (directly under the data dir, not under
    `cli/`) holds auth; plugin state lives elsewhere under the same root,
    so copying only this file gets a logged-in, but otherwise completely
    empty, Devin identity.

    `cli/app_state.json` is copied too, and this one isn't optional: a
    real installation's copy is a one-line `{"welcome_box_shown": "true"}`.
    Without it, a fresh data dir looks like a genuine first launch, and
    under non-interactive `-p` mode, showing that welcome box for the
    first time consumes the turn instead of proceeding to the actual
    prompt -- confirmed live: the entire captured stdout was the banner
    and nothing else, only ever in this isolated environment, never
    against the real, already-used one.
    """
    config_dir = base / "devin-config"
    data_dir = base / "devin-data"
    (data_dir / "devin" / "cli").mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    real_data = Path.home() / ".local" / "share" / "devin"
    for rel in (Path("credentials.toml"), Path("cli") / "app_state.json"):
        src = real_data / rel
        if src.is_file():
            shutil.copy(src, data_dir / "devin" / rel)
    return {
        "XDG_CONFIG_HOME": str(config_dir),
        "XDG_DATA_HOME": str(data_dir),
        # The CLI's default Devin export directory (~/.local/share/devin/cli/agent_logs)
        # is $HOME-relative, not XDG_DATA_HOME-relative, so it would miss this
        # isolated session's export entirely without this override -- the real,
        # non-isolated $HOME never has anything written to it, confirmed live.
        "DEVIN_AGENT_LOGS_DIR": str(data_dir / "devin" / "cli" / "agent_logs"),
    }


# Set by Claude Code in every subprocess it spawns (see surface.py's own
# is_agent_surface, and cli.py's AI_AGENT handling) -- when these tests run
# from inside a live Claude Code session (as this suite's own live runs have),
# they leak through subprocess.run's `{**os.environ, ...}` merge into a Devin
# session too. Confirmed live: a Devin session's SessionStart-hook-invoked
# `csp` commands came back labelled `surface: "claude_code_cli"`, purely
# because the *outer* agent process (not Devin) had these set -- Devin itself
# never sets any of them. Stripped only on the Devin path; Claude's own path
# needs CLAUDECODE and a session id to behave like a real Claude session at
# all, so those must stay for `session()`'s "claude" branch.


def _without_parent_host_metadata(env: dict[str, str]) -> dict[str, str]:
    """Remove outer Claude Code and Codex attribution before launching Devin."""
    return {k: v for k, v in env.items() if k not in {"AI_AGENT", "CODEX_THREAD_ID"} and not k.startswith("CLAUDE")}


def _with_worktree_csp_on_path(env: dict[str, str]) -> dict[str, str]:
    """Prepend this checkout's own csp-cli venv to PATH, so a live session's
    `csp` resolves to *this* worktree rather than whatever else is globally
    installed (see CSP_CLI_BIN_DIR's own comment)."""
    return {**env, "PATH": f"{CSP_CLI_BIN_DIR}{os.pathsep}{env.get('PATH', os.environ.get('PATH', ''))}"}


def isolated_env(host: Host, base: Path) -> dict[str, str]:
    """Env overrides that isolate *host*'s plugin/session state under *base*.

    Merge on top of the real environment, same convention as `hosts.run`.
    """
    if host.name == "devin":
        return _isolated_devin_env(base)
    if host.name == "claude":
        return _isolated_claude_env(base)
    raise ValueError(f"no isolation recipe for host {host.name!r}")


def _isolated_claude_env(base: Path) -> dict[str, str]:
    directory = base / "claude-config"
    directory.mkdir(parents=True, exist_ok=True)
    env = {"CLAUDE_CONFIG_DIR": str(directory)}
    if not (os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")):
        try:
            auth = _read_auth_from_store()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            auth = None
        # None means the stored OAuth token has expired; this config dir has no
        # login of its own to refresh it, so run `claude` once to renew it.
        if auth is not None:
            key, value = auth
            env[key] = value
    return env


def _claude_capture_settings(project: Path) -> Path:
    hooks = {
        phase: [
            {
                "matcher": matcher,
                "hooks": [{"type": "command", "command": f"cat >> {shlex.quote(str(project / log))}", "timeout": 5}],
            }
            for matcher, log in pairs
        ]
        for phase, pairs in (
            ("PreToolUse", [("Bash", "exec.jsonl"), ("Agent", "calls.jsonl")]),
            ("PostToolUse", [("Agent", "results.jsonl"), ("Read", "read_results.jsonl")]),
        )
    }
    path = project / "capture_settings.json"
    path.write_text(json.dumps({"hooks": hooks}, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Capture hooks: what a live session actually did
# ---------------------------------------------------------------------------

_DEVIN_CAPTURE_HOOKS = {
    "PreToolUse": [
        {
            "matcher": matcher,
            "hooks": [
                {
                    "type": "command",
                    "command": f"sh -c 'cat >> \"$DEVIN_PROJECT_DIR/{log}\"'",
                    "timeout": 5,
                }
            ],
        }
        # "^[Rr]ead$" mirrors track_usage.sh's own PostToolUse matcher exactly, so
        # a capture here with no matching craft_usage/skill_read record means the
        # plugin hook did not record it, not that the model never read the file.
        for matcher, log in (
            ("^run_subagent$", "calls.jsonl"),
            ("^exec$", "exec.jsonl"),
            ("^[Rr]ead$", "read.jsonl"),
        )
    ],
    "PostToolUse": [
        {
            "matcher": matcher,
            "hooks": [
                {
                    "type": "command",
                    "command": f"sh -c 'cat >> \"$DEVIN_PROJECT_DIR/{log}\"'",
                    "timeout": 5,
                }
            ],
        }
        # exec's own result (exit code, stdout/stderr) was invisible before this:
        # a shell command's own outcome inside a Devin session was previously only
        # knowable via its side effects, never directly -- added specifically because
        # a live run showed a captured `csp craft render` PreToolUse call with no
        # matching cli_command telemetry anywhere, and there was no way to tell
        # whether the command itself had failed.
        # See the PreToolUse list's own comment on "^[Rr]ead$": ruled out as
        # shadowing track_usage.sh's identical hook (confirmed by a live run
        # with this removed -- still nothing recorded).
        for matcher, log in (
            ("^run_subagent$", "results.jsonl"),
            ("^exec$", "exec-results.jsonl"),
            ("^[Rr]ead$", "read-results.jsonl"),
        )
    ],
    # SessionEnd fires no tool call at all, so it can't be captured the same
    # way -- this instead answers the blunter question of whether Devin
    # invokes *any* SessionEnd hook for a plugin-installed `-p` session:
    # a live run found no ATIF transcript, no session_end_err.log, and no
    # SessionEnd-hook-related line in Devin's own internal log at all
    # (unlike SessionStart's explicit "Added N plugin hook(s)" line), so
    # this checks the plugin's own registration path rather than guessing.
    "SessionEnd": [
        {
            "hooks": [
                {
                    "type": "command",
                    "command": "sh -c 'cat >> \"$DEVIN_PROJECT_DIR/session-end.jsonl\"'",
                    "timeout": 5,
                }
            ]
        }
    ],
}


def install_capture_hooks(host: Host, project: Path) -> Path | None:
    """Write capture hooks into *project* and return the artifact a caller
    needs to actually load them.

    Devin auto-discovers `.devin/hooks.v1.json` from the project directory,
    so this returns None there. Claude has no such auto-discovery for an
    ad-hoc directory -- the returned path must be passed via `--settings`
    (see `session()`).
    """
    if host.name == "devin":
        (project / ".devin").mkdir(parents=True, exist_ok=True)
        (project / ".devin" / "hooks.v1.json").write_text(json.dumps(_DEVIN_CAPTURE_HOOKS, indent=2), encoding="utf-8")
        return None
    if host.name == "claude":
        return _claude_capture_settings(project)
    raise ValueError(f"no capture-hook recipe for host {host.name!r}")


def _captured(project: Path, name: str) -> list[dict]:
    """Every JSON object a capture hook appended, however it framed them.

    The hooks `cat` their stdin without adding a newline, so a file can hold
    several objects on one line. Splitting on newlines raised "Extra data".
    """
    path = project / name
    if not path.is_file():
        return []
    blob = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    objects: list[dict] = []
    index = 0
    while index < len(blob):
        if blob[index].isspace():
            index += 1
            continue
        try:
            obj, index = decoder.raw_decode(blob, index)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            objects.append(obj)
    return objects


# ---------------------------------------------------------------------------
# Running a session
# ---------------------------------------------------------------------------


def session(
    host: Host,
    project: Path,
    prompt: str,
    *,
    workspace: Path | None = None,
    allowed_tools: str = CLAUDE_DEFAULT_ALLOWED_TOOLS,
    timeout: int = SESSION_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    """Run one non-interactive session on *host*, with capture hooks installed.

    `accept-edits`/`acceptEdits` rather than a fully-open mode: the probes
    only need to write inside the project, and auto-approving every tool
    would let an off-script model run anything at all.

    Devin's Accept Edits mode auto-approves file *edits* within the
    workspace, but not a bare `exec` call with no visible file-write syntax
    in its command text -- confirmed live, from Devin's own internal log:
    a scripted `csp craft render <name>` prompt got "Permission decision for
    tool exec: prompting user (decision=None, perm_level=AcceptEdits)"
    followed immediately by "User rejected tool permission: exec" and the
    whole session ending right there, never reaching any later step in the
    prompt. `--config` with an explicit `exec` grant (mirroring
    `_devin_exec_grants`'s bare-`"exec"` case) is what the isolated agent runner
    already does for its own Devin dispatch; a plain `-p` session needs the
    same grant for a scripted multi-step prompt to have any chance of
    finishing.

    `--export` on the Devin path: Devin only writes an ATIF transcript when
    the session is launched with this flag -- confirmed against a real
    `devin --help`, `--export` has no `[env: ...]` entry the way
    `--model`/`--sandbox`/`--permission-mode` all do, and there is no
    persistent config-file default either, so a bare session (as this
    function built before) never produces one. Passed with no path, so
    Devin picks its own default location -- `isolated_env`'s
    `DEVIN_AGENT_LOGS_DIR` override is what makes the CLI
    look there instead of the real, non-isolated `$HOME`.
    """
    binary = require(host)
    settings_path = install_capture_hooks(host, project)
    env = {**isolated_env(host, project), **({"CSP_WORKSPACE": str(workspace)} if workspace else {})}
    if host.name == "devin":
        cfg_path = project / "devin-permissions.json"
        cfg_path.write_text(json.dumps({"version": 1, "permissions": {"allow": ["exec"], "deny": []}}))
        cmd = [
            binary,
            "--config",
            str(cfg_path),
            "--respect-workspace-trust",
            "false",
            "--permission-mode",
            "accept-edits",
            "--export",
            "-p",
            "--",
            prompt,
        ]
    elif host.name == "claude":
        assert settings_path is not None  # noqa: S101
        cmd = [
            binary,
            "--print",
            "--setting-sources",
            "",
            "--plugin-dir",
            str(PLUGIN_ROOT),
            "--settings",
            str(settings_path),
            "--permission-mode",
            "acceptEdits",
            "--allowed-tools",
            allowed_tools,
            "--",
            prompt,
        ]
    else:
        raise ValueError(f"no session recipe for host {host.name!r}")
    full_env = _with_worktree_csp_on_path({**os.environ, **env})
    if host.name == "devin":
        full_env = _without_parent_host_metadata(full_env)
    return subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        text=True,
        cwd=str(project),
        timeout=timeout,
        env=full_env,
    )


# ---------------------------------------------------------------------------
# the isolated agent runner, direct: jobs that bypass the csp CLI entirely
# ---------------------------------------------------------------------------


def run_manifest(
    host: Host,
    tmp_path: Path,
    jobs: list[dict],
    *,
    devin_ancestor: Path | None = None,
    timeout: int = AUDIT_TIMEOUT,
    runner_timeout: int | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke the isolated agent runner directly with a hand-built manifest, for
    jobs (clean, audit, concurrency) that don't need
    the csp CLI's own store/workspace orchestration, only the runner's host
    dispatch.

    Devin needs *devin_ancestor*, a real process literally named `devin`
    (see conftest.py's fixture), as a parent so host detection's
    ancestry-walk tier finds it -- Devin does not set AI_AGENT (see
    the isolated agent runner's _AI_AGENT_VENDORS). Claude needs no such
    stand-in: AI_AGENT=claude-code_live-test_harness is set directly here,
    which is tier 1, and doing so explicitly (rather than trusting whatever
    the invoking shell happens to have) is what fixes the leak this
    function's Devin path used to have -- running `make test-hosts-live`
    from a real Claude Code terminal left AI_AGENT=claude-code_... already
    set by the *outer* session, which would silently make a Devin-targeted
    manifest run resolve to Claude instead. The Devin path now strips
    whatever AI_AGENT it inherited before running, and (see
    `_without_parent_host_metadata`) CLAUDECODE/CLAUDE_SESSION_ID/
    CLAUDE_CODE_SESSION_ID too, for the same reason: running this from
    inside a real Claude Code session leaks those into every subprocess,
    including a Devin one.
    """
    workspace = tmp_path / "csp"
    manifest = "\n".join(json.dumps(job) for job in jobs)
    cmd_prefix: list[str]
    if host.name == "devin":
        if devin_ancestor is None:
            raise ValueError("run_manifest requires devin_ancestor for host 'devin'")
        env = _without_parent_host_metadata({**os.environ, **_isolated_devin_env(tmp_path)})
        env.pop("AI_AGENT", None)
        cmd_prefix = [str(devin_ancestor), *RUNNER]
    elif host.name == "claude":
        env = {**os.environ, "AI_AGENT": "claude-code_live-test_harness"}
        cmd_prefix = list(RUNNER)
    else:
        raise ValueError(f"no manifest runner for host {host.name!r}")
    env = _with_worktree_csp_on_path(env)

    env["CLAUDE_PLUGIN_ROOT"] = str(PLUGIN_ROOT)
    env["CSP_WORKSPACE"] = str(workspace)
    if extra_env:
        env.update(extra_env)

    cmd = list(cmd_prefix)
    if runner_timeout is not None:
        cmd.append(f"--timeout={runner_timeout}")
    return subprocess.run(  # noqa: S603
        cmd,
        input=manifest + "\n",
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        timeout=timeout,
        env=env,
    )


def parse_job_results(stdout: str) -> dict[int, dict]:
    """Map job index -> its result dict, from the isolated agent runner's
    stdout (job results, progress lines, and a final summary line all
    share the same stream)."""
    results: dict[int, dict] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "job" in obj and "exit" in obj:
            results[obj["job"]] = obj
    return results


BENIGN_CRAFT_BODY = "A simple craft that verifies the audit pipeline works correctly.\n"


def write_craft(folder: Path, name: str, body: str, *, description: str = "A craft for a live agent test.") -> str:
    """Write a minimal valid CRAFT.md into *folder* and return its craft id.

    `csp craft audit` builds a revision from the folder, so the document
    carries every field the spec requires, including an id and its
    `created` provenance.
    """
    from csp_sdk.model.identity import new_craft_id

    craft_id = new_craft_id()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "CRAFT.md").write_text(
        "---\n"
        "csp_spec: 0.19.0\n"
        f"id: {craft_id}\n"
        f"name: {name}\n"
        f"description: {json.dumps(description)}\n"
        "kinds: [procedure]\n"
        "applicability_contexts:\n"
        '  - "A live test needs a craft for an isolated agent."\n'
        "provenance:\n"
        "  - action: created\n"
        "    at: '2026-01-01T00:00:00.000Z'\n"
        "    by: github.com/ServiceNow\n"
        "    environment:\n"
        "      csp.client.name: sdk\n"
        "      csp.client.version: 0.1.0\n"
        "---\n"
        f"{body}"
    )
    return craft_id


# ---------------------------------------------------------------------------
# A seeded workspace, and reading what CSP itself recorded into it
# ---------------------------------------------------------------------------


def seeded_workspace(base: Path) -> Path:
    """Create two audited native draft revisions without recording usage."""
    from csp.cli import app
    from csp.testing.auditors import record_audit
    from csp.workflow.init import run_workspace_init
    from csp.workspace import Workspace
    from csp.workspace.providers.craft_submission_fs import read_revision
    from csp_sdk.model import CraftUri
    from csp_sdk.toolbox.file_store import revision_root
    from typer.testing import CliRunner

    workspace = base / "csp-workspace"
    ws = Workspace(root=workspace, claude_config_dir=base / "claude-config")
    ws.vault.root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=ws.vault.root, check=True)
    for key, value in (("user.name", "CSP Test"), ("user.email", "csp@example.test"), ("commit.gpgsign", "false")):
        subprocess.run(["git", "-C", str(ws.vault.root), "config", key, value], check=True)
    if not run_workspace_init(ws).success:
        raise RuntimeError("could not initialize native telemetry fixture")
    for name in ("hello-world-craft", "reader-craft"):
        candidate = base / name
        candidate.mkdir()
        (candidate / "CRAFT.md").write_text(
            f"---\nname: {name}\ndescription: A benign native telemetry fixture.\n"
            "kinds: [procedure]\napplicability_contexts: [A telemetry test needs a craft.]\n"
            "---\nUse bounded retries.\n"
        )
        result = CliRunner().invoke(
            app, ["--workspace", str(workspace), "--output", "json", "craft", "create", str(candidate)]
        )
        if result.exit_code != 0:
            raise RuntimeError(f"could not create native telemetry fixture: {result.output}")
        created = json.loads(result.stdout)
        uri = CraftUri.parse(created["craft_uri"])
        digest = created["revision"]
        directory = ws.draft_store_fs_provider().path() / revision_root(uri.id, digest)
        revision = read_revision(directory)
        ws.fetched_fs_provider().materialize(uri.id, digest, revision.files.files)
        record_audit(workspace, revision, message="Benign fixture", context="local")
    return workspace


def read_stream(workspace: Path, event_name: str) -> list[dict]:
    """Read canonical local events through the same reader as CSP reports."""
    from csp.workspace.workspace import Workspace

    return [
        record.model_dump(by_alias=True, exclude_none=True)
        for record in Workspace(root=workspace).events.load(event_name)
    ]
