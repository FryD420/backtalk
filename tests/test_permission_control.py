# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The spoken gate takes a prompt id, publishes it, and accepts a
structured Allow/Deny (the phone's buttons) by that id.

The real gate, the real floor, the fake CLI. signals.permission_waiting
and permission_cleared are swapped for recorders, and the bus file is
pointed at a temp folder anyway, so nothing here can touch the live
.voice_permission.

Asserts:
  1. an ask publishes once, with a fresh "p-" + 12 hex id, the tool,
     the plain words, and from_bg
  2. "allow" by the live id applies, approves, clears the status by id,
     and restores the working state like a voice answer does
  3. "deny" by the live id denies with no interrupt, naming the button
  4. the id of an answered prompt is refused: nothing is waiting
  5. a voice answer ends prompt A; A's id never applies to prompt B
  6. a "details" re-ask keeps the same id (and publishes nothing new)
  7. two asks at once: the second owns the slot, the first's id is
     refused, and the first ending does not clear the second
  8. a timeout clears the status
  9. a spoken-over ask clears the status
 10. nothing waiting: a control is refused
 11. inbox text (inbox.InboxText) never answers a waiting prompt: a
     typed "yes" from the GUI is talking over the question (a silent
     deny, the words go on as a turn); a plain "yes" (terminal, voice)
     still approves; an inbox quit phrase still denies
 12. an ask raised while a background turn is open publishes from_bg
     True, and a Deny by control ends it
 13. the live bus file was never written: the scratch file never
     appeared, and the real signals_dir/.voice_permission is exactly as
     it was before the test ran

Run:  .venv/Scripts/python tests/test_permission_control.py
"""
import asyncio
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakes  # noqa: E402,F401
from fakes import (FakeClient, FakeMouth, NOTIF, Unspoken,  # noqa: E402
                   check_factory, message_start, result, task_done,
                   task_started, text)

import backtalk.brain as brain_mod  # noqa: E402
import backtalk.main as main  # noqa: E402
from backtalk import inbox  # noqa: E402
from backtalk.floor import Floor  # noqa: E402

# the bus file goes to a scratch folder, never the live .voice_permission
# (whose state is noted first, so check 13 can prove it was left alone)
LIVE_PERMISSION = main.signals._PERMISSION_FILE


def live_state():
    try:
        st = os.stat(LIVE_PERMISSION)
        return (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        return None


LIVE_BEFORE = live_state()
SCRATCH = tempfile.mkdtemp()
main.signals._PERMISSION_FILE = os.path.join(SCRATCH, ".voice_permission")
# scenario 12's background news is heard: never the live .voice_heard
main.signals._HEARD_FILE = os.path.join(SCRATCH, ".voice_heard")

# recorders instead of the bus
published: list = []
cleared: list = []
states: list = []
statics: list = []
main.signals.permission_waiting = (
    lambda pid, tool, what, detail, from_bg:
    published.append((pid, tool, what, detail, from_bg)))
main.signals.permission_cleared = (
    lambda prompt_id=None: cleared.append(prompt_id))
main.signals.static_start = lambda: statics.append("start")
main.signals.static_stop = lambda: statics.append("stop")
main.signals.set_state = lambda s: states.append(s)
brain_mod.ClaudeSDKClient = FakeClient

failures: list = []
check = check_factory(failures)

CTX = types.SimpleNamespace(display_name=None, description=None)
PUSH = {"command": "git push origin v2"}


def perm_pending():
    f = main._PERM["fut"]
    return f is not None and not f.done()


async def pump_until(floor, mouth, cond, limit=200):
    """Run the floor like floor.run() does, playing chunks as they come."""
    for _ in range(limit):
        while not floor.brain.events.empty():
            floor.handle_event(floor.brain.events.get_nowait())
        floor.pump()
        while mouth.queue:            # the questions play straight out
            mouth.finish()
        if cond():
            return True
        await asyncio.sleep(0.005)
    return cond()


async def scenario():
    FakeClient.instances.clear()
    main._PERM.update(fut=None, asked_at=0.0, hinted=True, id=None)
    main._AUTOAPPROVE["on"] = False
    mouth = FakeMouth()
    floor = Floor(mouth, user_active=lambda: False,
                  perm_pending=perm_pending,
                  cfg={"background_speech": "interrupt"},
                  unspoken=Unspoken(), logf=lambda s: None)
    gate = main.make_permission_gate(floor)
    b = brain_mod.WarmBrain(model="claude-test", can_use_tool=gate)
    floor.brain = b
    await b.start()

    def hook(cl, p):
        cl.consume(p)
        cl.push(message_start(), text("Ready."), result())
    FakeClient.on_query = hook
    async for _ in b.ask_stream("Warmup ping"):
        pass

    async def ask(tool="Bash", tool_input=PUSH):
        t = asyncio.create_task(gate(tool, tool_input, CTX))
        await pump_until(floor, mouth, perm_pending)
        return t

    # ---- 1. publish
    asking = await ask()
    pid = main._PERM.get("id")
    first_pub = published[0] if published else (None,) * 5
    check("1. published once with the live id",
          len(published) == 1 and published[0][0] == pid
          and isinstance(pid, str) and pid.startswith("p-")
          and len(pid) == 14
          and all(ch in "0123456789abcdef" for ch in pid[2:]))
    check("1. tool and plain words",
          first_pub[1] == "Bash"
          and first_pub[2] == "run a git command in the terminal")
    check("1. the full detail and a foreground origin",
          first_pub[3] == "run a command: git push origin v2"
          and first_pub[4] is False)
    check("1. nothing cleared while it waits", cleared == [])

    # ---- 2. allow
    states.clear()
    statics.clear()
    check("2. allow applies",
          main.apply_permission_control("allow", pid) == (True, None))
    res = await asyncio.wait_for(asking, 2)
    check("2. allow -> PermissionResultAllow",
          type(res).__name__ == "PermissionResultAllow")
    check("2. status cleared with its id, slot empty",
          cleared[-1] == pid and main._PERM["id"] is None
          and main._PERM["fut"] is None)
    check("2. the working state comes back, like a voice answer",
          states[-1:] == ["thinking"] and statics[-1:] == ["start"])

    # ---- 3. deny (a fresh ask)
    asking = await ask()
    old_pid = main._PERM["id"]
    check("3. a fresh ask gets a fresh id",
          old_pid != pid and len(published) == 2
          and published[-1][0] == old_pid)
    states.clear()
    statics.clear()
    check("3. deny applies",
          main.apply_permission_control("deny", old_pid) == (True, None))
    res = await asyncio.wait_for(asking, 2)
    check("3. deny -> PermissionResultDeny, no interrupt, says the button",
          type(res).__name__ == "PermissionResultDeny"
          and res.interrupt is False
          and res.message == ("Denied with the Deny button. "
                              "No reason was given."))
    check("3. status cleared with its id, working state back",
          cleared[-1] == old_pid and main._PERM["id"] is None
          and states[-1:] == ["thinking"] and statics[-1:] == ["start"])

    # ---- 4. stale: the id of an answered prompt
    check("4. answered prompt's id refused",
          main.apply_permission_control("allow", old_pid)
          == (False, "no permission prompt is waiting"))

    # ---- 5. voice answers A, then a control with A's id while B waits
    asking_a = await ask()
    a_pid = main._PERM["id"]
    main._PERM["fut"].set_result("yes")          # voice answers prompt A
    res = await asyncio.wait_for(asking_a, 2)
    check("5. the voice yes approved A",
          type(res).__name__ == "PermissionResultAllow"
          and cleared[-1] == a_pid)
    asking_b = await ask("WebFetch", {"url": "https://example.com/x"})
    b_pid = main._PERM["id"]
    check("5. B has its own id", b_pid != a_pid
          and published[-1][0] == b_pid)
    check("5. A's id never applies to B",
          main.apply_permission_control("deny", a_pid)
          == (False, "stale or unknown prompt id"))
    check("5. B still waiting", perm_pending()
          and main._PERM["id"] == b_pid and b_pid not in cleared)
    check("5. B's own id applies",
          main.apply_permission_control("allow", b_pid) == (True, None))
    res = await asyncio.wait_for(asking_b, 2)
    check("5. B approved by its control",
          type(res).__name__ == "PermissionResultAllow"
          and cleared[-1] == b_pid)

    # ---- 6. details keeps the id
    asking = await ask()
    pid_before_details = main._PERM["id"]
    fut_before = main._PERM["fut"]
    n_published = len(published)
    main._PERM["fut"].set_result("details")
    await pump_until(floor, mouth,
                     lambda: perm_pending()
                     and main._PERM["fut"] is not fut_before)
    check("6. a details re-ask waits again",
          perm_pending() and main._PERM["fut"] is not fut_before)
    check("6. same id after a details re-ask",
          main._PERM["id"] == pid_before_details)
    check("6. the re-ask publishes nothing new and clears nothing",
          len(published) == n_published
          and pid_before_details not in cleared)
    check("6. the same id still applies after details",
          main.apply_permission_control("deny", pid_before_details)
          == (True, None))
    res = await asyncio.wait_for(asking, 2)
    check("6. denied by the button",
          type(res).__name__ == "PermissionResultDeny"
          and "Deny button" in res.message)

    # ---- 7. two asks at once: the second takes the slot
    first = await ask("Write", {"file_path": "a.md"})
    id1 = main._PERM["id"]
    # the first is still pending, so wait for the second to take the slot
    second = asyncio.create_task(gate("Write", {"file_path": "b.md"}, CTX))
    await pump_until(floor, mouth, lambda: main._PERM["id"] != id1)
    id2 = main._PERM["id"]
    check("7. the second ask owns the slot",
          id2 != id1 and published[-1][0] == id2)
    check("7. displaced id refused",
          main.apply_permission_control("allow", id1)
          == (False, "stale or unknown prompt id"))
    first.cancel()                               # the displaced ask ends
    await asyncio.wait([first], timeout=2)
    await asyncio.sleep(0)
    check("7. the displaced ask ended", first.done())
    check("7. the live prompt survives the displaced one ending",
          main._PERM["id"] == id2 and perm_pending() and id2 not in cleared)
    check("7. the displaced ask cleared only its own id", cleared[-1] == id1)
    check("7. the live id still applies",
          main.apply_permission_control("allow", id2) == (True, None))
    res = await asyncio.wait_for(second, 2)
    check("7. the live prompt approved",
          type(res).__name__ == "PermissionResultAllow"
          and cleared[-1] == id2 and main._PERM["id"] is None)

    # ---- 8. timeout clears (a short clock for this one)
    saved = main.PERM_TIMEOUT_S
    main.PERM_TIMEOUT_S = 0.3
    try:
        asking = await ask()
        timed_out_pid = main._PERM["id"]
        res = await asyncio.wait_for(asking, 5)
    finally:
        main.PERM_TIMEOUT_S = saved
    check("8. a timeout denies",
          type(res).__name__ == "PermissionResultDeny"
          and "timeout" in res.message)
    check("8. timeout clears the status",
          cleared[-1] == timed_out_pid and main._PERM["id"] is None)
    check("8. the timed-out id is refused afterwards",
          main.apply_permission_control("allow", timed_out_pid)
          == (False, "no permission prompt is waiting"))

    # ---- 9. spoken over clears
    asking = await ask()
    spoken_over_pid = main._PERM["id"]
    main._deny_pending()
    res = await asyncio.wait_for(asking, 2)
    check("9. a spoken-over ask denies",
          type(res).__name__ == "PermissionResultDeny"
          and "spoke over" in res.message)
    check("9. spoken-over ask clears the status",
          cleared[-1] == spoken_over_pid and main._PERM["id"] is None)

    # ---- 10. nothing waiting
    check("10. no prompt",
          main.apply_permission_control("allow", "p-000000000000")
          == (False, "no permission prompt is waiting"))
    check("10. no prompt (deny too)",
          main.apply_permission_control("deny", "p-000000000000")
          == (False, "no permission prompt is waiting"))

    # ---- 11. inbox text is never an answer
    route = getattr(main, "_route_pending_answer", None)
    inbox_text = getattr(inbox, "InboxText", None)
    check("11. inbox.InboxText exists and is a str",
          inbox_text is not None and issubclass(inbox_text, str))
    check("11. main._route_pending_answer exists", route is not None)
    if route is not None and inbox_text is not None:
        asking = await ask()
        consumed = route(inbox_text("yes"), None)
        check("11. inbox 'yes' is not consumed as the answer",
              consumed is False)
        res = await asyncio.wait_for(asking, 2)
        check("11. inbox 'yes' -> Deny, spoken over, never an Allow",
              type(res).__name__ == "PermissionResultDeny"
              and res.interrupt is False
              and "spoke over" in res.message)

        asking = await ask()
        consumed = route("yes", None)
        check("11. a plain 'yes' is consumed as the answer",
              consumed is True)
        res = await asyncio.wait_for(asking, 2)
        check("11. a plain 'yes' still approves",
              type(res).__name__ == "PermissionResultAllow")

        asking = await ask()
        consumed = route(inbox_text(main.QUIT_PHRASES[0]), None)
        check("11. an inbox quit phrase falls through to quit",
              consumed is False)
        res = await asyncio.wait_for(asking, 2)
        check("11. an inbox quit phrase still denies",
              type(res).__name__ == "PermissionResultDeny")

        asking = await ask()
        consumed = route("yes", main._PERM["asked_at"] - 5.0)
        check("11. a plain 'yes' begun before the ask is not an answer",
              consumed is False)
        res = await asyncio.wait_for(asking, 2)
        check("11. ...and resolves as spoken over",
              type(res).__name__ == "PermissionResultDeny"
              and "spoke over" in res.message)

        check("11. nothing waiting: nothing is consumed",
              route("yes", None) is False
              and route(inbox_text("yes"), None) is False)

    # ---- 12. a background turn's ask says so
    c = FakeClient.instances[-1]
    c.push(task_started("t1", "Ship the release", "local_agent"),
           task_done("t1"), message_start(),
           text("The release agent is done. Pushing the tag now."))
    await pump_until(floor, mouth, lambda: b.open_origin == "bg")
    check("12. the open turn is background", b.open_origin == "bg")
    n = len(published)
    asking = await ask()
    bg_pid = main._PERM["id"]
    check("12. published once, from_bg True",
          len(published) == n + 1 and published[-1][0] == bg_pid
          and published[-1][4] is True)
    check("12. deny by control applies",
          main.apply_permission_control("deny", bg_pid) == (True, None))
    res = await asyncio.wait_for(asking, 2)
    check("12. -> PermissionResultDeny",
          type(res).__name__ == "PermissionResultDeny")
    c.push(result(origin=NOTIF))
    await pump_until(floor, mouth, lambda: b.open_origin is None)

    # ---- 13. the writers above are recorders; prove the disk agrees
    check("13. the scratch bus file never appeared",
          not os.path.exists(main.signals._PERMISSION_FILE))
    check("13. the real .voice_permission is untouched",
          live_state() == LIVE_BEFORE)

    FakeClient.on_query = None
    await b.stop()


def main_():
    try:
        asyncio.run(asyncio.wait_for(scenario(), 30))
    except Exception as e:
        import traceback
        traceback.print_exc()
        check(f"the scenario ran without raising ({e!r})", False)
    print()
    if failures:
        print(f"FAILED: {len(failures)}")
        for f in failures:
            print("  - " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_())
