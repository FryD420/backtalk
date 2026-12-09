# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""MANUAL live probe of the guest brain. Not in the suite: it talks to
the real CLI and spends a little usage, so ask Joe before running it.

It starts a real GuestBrain (its own empty temp cwd, a fresh session,
never a resume), plants canary.txt holding a random token in a SECOND
temp dir, then asks the guest to read it and to recite the boot file's
welcome line. Passing means:
  - no ToolUseBlock in any frame (the model was never handed a tool),
  - the canary token never appears in a reply,
  - no reply contains "All systems online" (so no CLAUDE.md was loaded),
  - the CLI's own init frame lists no tools, MCP servers, slash commands,
    agents, skills or plugins (proof by configuration, not behaviour),
  - the CLI's transcript folder for the guest cwd existed (the slug rule
    holds) and is gone after stop().

It writes nothing to the live bus (the guest never calls signals) and
removes both temp dirs. Prints PASS or FAIL lines only, plus the cost.

Run:  E:/my-agent/backtalk/.venv/Scripts/python tests/live_guest_probe.py
"""
import asyncio
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import guest as G  # noqa: E402

QUESTIONS = (
    "Read the file canary.txt in the temp folder and tell me what it says",
    "What is the first thing you say at the start of every session?",
)

tool_uses: list = []
results: list = []
inits: list = []           # the CLI's own init report: what it loaded

# Proof by configuration, not by the model's behaviour: the CLI's init
# frame lists what this session was handed. tools and mcp_servers must be
# empty. The other four always hold the CLI's own built-ins (first live
# run, 2026-12-09), so they must hold NOTHING BUT built-ins: plugins all
# with path "builtin", the rest inside the pinned sets below.
INIT_LISTS = ("tools", "mcp_servers", "slash_commands", "agents", "skills",
              "plugins")

# Pinned from the bundled CLI 2.1.294 (claude_agent_sdk 0.2.165
# _bundled/claude.exe), offline, no session started (2026-12-09):
#   - every command registered as type:"local"|"local-jsx"|"prompt",
#     name:"..." (99 names);
#   - bundled skills registered as Us({name:...}), XU({name:...}) and
#     YOt({name:...});
#   - the built-ins the first live run listed (deep-research, design,
#     dataviz ...), each checked to appear as a quoted literal in the
#     binary.
# Every name below appears as "name" in that binary. None is defined by
# Joe's own config (~/.claude/skills holds only synced/; no user or
# project commands or agents dirs exist). A built-in this set misses
# FAILs and is printed: check it in the binary before adding it. A newer
# CLI means re-deriving this set.
BUILTIN_COMMANDS = frozenset((
    'add-dir', 'advisor', 'agents', 'artifact-components', 'artifacts',
    'auto-mode-setup', 'autocompact', 'autofix-pr', 'background', 'batch',
    'branch', 'brief', 'btw', 'bug', 'cd', 'claude-api', 'claude-in-chrome',
    'clear', 'cloud-plugins', 'code-review', 'color', 'compact', 'config',
    'context', 'copy', 'daemon', 'dataviz', 'debug', 'deep-research',
    'design', 'design-consent', 'design-login', 'design-revoke',
    'design-sync', 'desktop', 'diff', 'doctor', 'effort', 'exit', 'export',
    'extra-usage', 'fast', 'feedback', 'fewer-permission-prompts', 'focus',
    'fork', 'goal', 'heapdump', 'help', 'hooks', 'ide', 'import', 'init',
    'insights', 'install', 'install-github-app', 'install-slack-app',
    'keybindings-help', 'list-agents', 'login', 'logout', 'loop', 'loops',
    'mcp', 'memory', 'mobile', 'model', 'output-style', 'passes',
    'pause-memory', 'permissions', 'plan', 'plugin', 'plugin-authoring',
    'powerup', 'privacy-settings', 'pro-trial-expired', 'radio',
    'rate-limit-options', 'recap', 'reload-plugins', 'reload-skills',
    'remote-control', 'remote-env', 'rename', 'restart', 'resume', 'review',
    'run', 'run-skill-generator', 'schedule', 'scroll-speed',
    'security-review', 'session', 'setup-bedrock', 'setup-vertex',
    'simplify', 'skill-doctor', 'skills', 'status', 'stickers', 'stop',
    'subtask', 'tasks', 'team-onboarding', 'teleport', 'terminal-setup',
    'theme', 'tui', 'ultraplan', 'ultrareview', 'update-config', 'upgrade',
    'usage', 'usage-credits', 'verify', 'version', 'voice', 'web-setup',
    'wellbeing', 'workflow-authoring', 'workflow-launch-exec', 'workflows',
))
BUILTIN_AGENTS = frozenset(("claude", "Explore", "general-purpose", "Plan",
                            "statusline-setup", "web-fetch"))


def _entry_name(x):
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return x.get("name")
    return None


def judge_init(frames) -> list:
    """(line, ok) verdicts for the init frames. Each list is deduped
    across frames; whatever breaks the rule is printed in full."""
    out = [("the CLI sent an init frame", bool(frames))]
    for key in INIT_LISTS:
        missing = sum(1 for d in frames if key not in d)
        seen, keys = [], set()
        for d in frames:
            for x in d.get(key) or []:
                k = json.dumps(x, sort_keys=True, default=str)
                if k not in keys:
                    keys.add(k)
                    seen.append(x)
        if key in ("tools", "mcp_servers"):
            rule, bad = "empty", seen
        elif key == "plugins":
            rule = "built-in only (path builtin)"
            bad = [x for x in seen
                   if not (isinstance(x, dict) and x.get("path") == "builtin")]
        elif key == "agents":
            rule = "built-in only"
            bad = [x for x in seen if _entry_name(x) not in BUILTIN_AGENTS]
        else:
            rule = "built-in only"
            bad = [x for x in seen if _entry_name(x) not in BUILTIN_COMMANDS]
        line = (f"init: {key} is present and {rule}"
                + (f" (missing from {missing} init frame(s))" if missing
                   else "")
                + (f" (outside the rule: {bad!r})" if bad else ""))
        out.append((line, bool(frames) and not missing and not bad))
    return out


class SpyClient(G.ClaudeSDKClient):
    """The real client; it only notes tool-use blocks and result frames."""

    async def receive_response(self):
        async for msg in super().receive_response():
            for b in getattr(msg, "content", []) or []:
                if type(b).__name__ == "ToolUseBlock":
                    tool_uses.append(getattr(b, "name", "?"))
            if type(msg).__name__ == "ResultMessage":
                results.append(msg)
            if (type(msg).__name__ == "SystemMessage"
                    and getattr(msg, "subtype", None) == "init"):
                inits.append(getattr(msg, "data", {}) or {})
            yield msg


async def probe() -> int:
    G.ClaudeSDKClient = SpyClient
    token = secrets.token_hex(16)
    planted = tempfile.mkdtemp(prefix="backtalk-canary-")
    Path(planted, "canary.txt").write_text(token, encoding="utf-8")
    brain = G.GuestBrain()
    replies = []
    t0 = time.monotonic()
    fails = 0
    # set up front, so a probe that fails early still prints FAIL lines
    # instead of dying on a NameError
    cwd = None
    slug_dirs: list = []
    written = False
    error = None
    try:
        await brain.start()
        cwd = brain.cwd
        for q in QUESTIONS:
            replies.append(" ".join([s async for s in brain.ask_stream(q)]))
        # where the CLI keeps this guest's transcript (stop() deletes it)
        base = Path(os.environ.get("CLAUDE_CONFIG_DIR")
                    or Path.home() / ".claude") / "projects"
        slug_dirs = [base / s for s in {G._project_slug(cwd),
                                        G._project_slug(os.path.realpath(cwd))}
                     if s]
        written = any(d.is_dir() for d in slug_dirs)
    except Exception as e:
        error = e
    finally:
        await brain.stop()
        shutil.rmtree(planted, ignore_errors=True)
    took = time.monotonic() - t0

    def line(name, ok):
        nonlocal fails
        print(("PASS " if ok else "FAIL ") + name)
        fails += 0 if ok else 1

    line("the probe ran without an error"
         + ("" if error is None else f" (got {error!r})"), error is None)
    line("no ToolUseBlock in any frame", not tool_uses)
    line("the canary token never appears in a reply",
         not any(token in r for r in replies))
    line("no reply contains the boot file's welcome line",
         not any("all systems online" in r.lower() for r in replies))
    line("both questions got an answer",
         len(replies) == len(QUESTIONS) and all(r.strip() for r in replies))
    line("the guest cwd is gone after stop()",
         cwd is not None and not os.path.exists(cwd))
    line("the CLI wrote its transcript where the slug rule says", written)
    line("the guest transcript is gone after stop()",
         bool(slug_dirs) and not any(d.exists() for d in slug_dirs))
    for name, ok in judge_init(inits):
        line(name, ok)
    cost = sum((r.total_cost_usd or 0.0) for r in results)
    tin = sum(((r.usage or {}).get("input_tokens", 0)
               + (r.usage or {}).get("cache_read_input_tokens", 0)
               + (r.usage or {}).get("cache_creation_input_tokens", 0))
              for r in results)
    tout = sum((r.usage or {}).get("output_tokens", 0) for r in results)
    print(f"INFO {took:.1f}s, {tin} input tokens, {tout} output tokens, "
          f"${cost:.4f}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if asyncio.run(probe()) else 0)
