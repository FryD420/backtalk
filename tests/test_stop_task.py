# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""WarmBrain.stop_task: stop ONE background agent by id.

Asserts:
  1. the named task is stopped through the SDK's stop_task
  2. never through the client's bare interrupt, and the other agent is
     left alone
  3. an unknown id is refused without calling the SDK
  4. a task that already finished is refused
  5. an SDK error comes back as a refusal, not an exception
  6. a disconnected brain refuses
  7. the stop_task source never mentions the interrupt call

Run:  .venv/Scripts/python tests/test_stop_task.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakes  # noqa: E402
from fakes import (FakeClient, check_factory, message_start,  # noqa: E402
                   result, task_done, task_started, text)

import backtalk.brain as brain_mod  # noqa: E402

# no bus files from a unit test
for _n in ("turn_end", "activity", "unspoken", "set_state"):
    if hasattr(brain_mod.signals, _n):
        setattr(brain_mod.signals, _n, lambda *a, **k: None)
brain_mod.signals.set_rate_limit = lambda *a, **k: None
brain_mod.ClaudeSDKClient = FakeClient

failures: list = []
check = check_factory(failures)


async def settle(c):
    """Let the reader take every frame pushed so far."""
    for _ in range(200):
        if c.frames.empty():
            break
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)


async def scenario():
    FakeClient.instances.clear()
    b = brain_mod.WarmBrain(model="claude-test")
    await b.start()
    c = FakeClient.instances[-1]

    def hook(cl, p):
        cl.consume(p)
        cl.push(message_start(), text("Ready."), result())
    FakeClient.on_query = hook
    async for _ in b.ask_stream("Warmup ping"):
        pass

    c.push(task_started("t1", "Build the APK"),
           task_started("t2", "Run the tests"))
    await settle(c)
    check("1. stops the named task",
          await b.stop_task("t1") == (True, None) and c.stopped == ["t1"])
    check("2. never interrupts", c.interrupts == 0)
    check("2. the other agent is untouched", "t2" not in c.stopped)
    check("3. unknown id refused, no call",
          await b.stop_task("zzz") == (False, "no running task with that id")
          and c.stopped == ["t1"])
    c.push(task_done("t1", "stopped"))
    await settle(c)
    check("4. finished task refused",
          await b.stop_task("t1") == (False, "that task already finished"))

    def boom(cl, tid):
        raise RuntimeError("cli said no")
    FakeClient.on_stop_task = boom
    try:
        r = await b.stop_task("t2")
    finally:
        FakeClient.on_stop_task = None
    check("5. an SDK error is a refusal",
          r[0] is False and "cli said no" in (r[1] or ""))
    await b.stop()
    check("6. disconnected refused",
          await b.stop_task("t2")
          == (False, "the voice session is not connected"))
    src = Path(brain_mod.__file__).read_text(encoding="utf-8")
    body = src.split("async def stop_task", 1)[1].split("\n    async def ", 1)[0]
    check("7. stop_task never calls interrupt", "interrupt(" not in body)


try:
    asyncio.run(scenario())
finally:
    FakeClient.on_query = None
    FakeClient.on_stop_task = None

if failures:
    print("FAILED:", failures)
    sys.exit(1)
print("all checks passed")
