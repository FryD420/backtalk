# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The plan-usage readout (.voice_rate_limits), unlimited windows included.

Why this exists. On 2026-12-28 Joe's plan stopped limiting the five-hour
window: the CLI's usage report came back with five_hour null and
seven_day filled in. _pull_rate_limits skipped the empty window, and
set_rate_limit's merge kept that window's last reading, so the Jarvis
app froze on a five-hour 96% that no longer existed. A window that is
empty (null, missing or {}) while another window is filled in is now
recorded as {"unlimited": true}. With every window empty nothing can be
told, and nothing changes.

Asserts:
  1. set_rate_limit_unlimited replaces a window's reading with exactly
     {"unlimited": true} and keeps the other window; a later reading
     replaces the marker again
  2. today's report (five_hour null, seven_day 0.0) -> five_hour
     unlimited, seven_day 0.0 with its reset as a unix epoch
  3. five_hour missing, or {}, reads the same as null
  4. the mirror: seven_day empty, five_hour filled -> seven_day unlimited
  5. every window empty (rate_limits {}, rate_limits null because
     rate_limits_available is false, both windows null), or the only
     other window malformed -> nothing written, the old readings stay
  6. both windows filled -> two readings, no marker
  7. show_usage off, or a failing request -> nothing written
  8. like every bus write, the marker never raises (unwritable path);
     an empty window name writes nothing

Every write goes to a temp file; the live bus file is never touched.

Run:  .venv/Scripts/python tests/test_rate_limits.py
"""
import asyncio
import copy
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtalk import signals  # noqa: E402

TMP = tempfile.mkdtemp(prefix="backtalk-ratelimits-")
PATH = os.path.join(TMP, ".voice_rate_limits")
signals._RATE_LIMIT_FILE = PATH          # before anything can write

import backtalk.brain as brain_mod  # noqa: E402
from backtalk.config import CFG  # noqa: E402

failures = []


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


# The live file on 2026-12-28 at 14:45: a five-hour reading from before
# the plan change, held there by the merge.
STALE = {"five_hour": {"utilization": 0.96, "resets_at": 1798487400},
         "seven_day": {"utilization": 0.01, "resets_at": 1799074800}}

# Windows as the CLI reports them: utilization 0-100, resets_at ISO 8601.
WEEK = {"utilization": 0.0, "resets_at": "2027-01-04T15:00:00+00:00"}
FIVE = {"utilization": 40.0, "resets_at": "2026-12-29T01:00:00+00:00"}
# ...and as the bus stores them: a 0..1 fraction, a unix epoch.
WEEK_ON_BUS = {"utilization": 0.0, "resets_at": 1799074800}
FIVE_ON_BUS = {"utilization": 0.4, "resets_at": 1798506000}
UNLIMITED = {"unlimited": True}


def usage_report(windows, available=True):
    """The CLI's get_usage answer with every documented field (its schema
    in the bundled CLI, SDK 0.2.165). `windows` fills rate_limits; a
    window left out of it is missing from the report, which the schema
    allows. The other blocks are filled in on purpose: they are not
    windows any reader shows, and must not count as one."""
    rl = {"seven_day_oauth_apps": None, "seven_day_opus": None,
          "seven_day_sonnet": None,
          "model_scoped": [{"display_name": "Fable", "utilization": 0.0,
                            "resets_at": "2027-01-04T15:00:00+00:00"}],
          "extra_usage": {"is_enabled": False, "monthly_limit": None,
                          "used_credits": None, "utilization": None,
                          "currency": None}}
    rl.update(windows)
    return {"session": {"total_cost_usd": 0.0, "total_api_duration_ms": 0,
                        "total_duration_ms": 0, "total_lines_added": 0,
                        "total_lines_removed": 0, "model_usage": {}},
            "subscription_type": "max",
            "rate_limits_available": available,
            "rate_limits": rl if available else None}


class StubQuery:
    """Answers the get_usage control request with a canned report, or
    raises it when it is an exception. Records every request."""

    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    async def _send_control_request(self, req):
        self.asked.append(req)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return copy.deepcopy(self.answer)


def seed(start):
    """The bus as a running voice line holds it: in memory and on disk."""
    signals._rate_limits.clear()
    signals._rate_limits.update(copy.deepcopy(start))
    with open(PATH, "w") as f:
        f.write(json.dumps(start))


def on_disk():
    with open(PATH) as f:
        return json.load(f)


def pull(answer, start=STALE):
    """One real _pull_rate_limits against `answer`, from `start`.
    Returns (the file, the in-memory merge, the requests made)."""
    seed(start)
    b = brain_mod.WarmBrain(model="claude-test")
    q = StubQuery(answer)
    b._client = SimpleNamespace(_query=q)
    asyncio.run(b._pull_rate_limits())
    return on_disk(), copy.deepcopy(signals._rate_limits), q.asked


ASKED = [{"subtype": "get_usage"}]


def t1_marker_replaces_and_is_replaced():
    seed(STALE)
    signals.set_rate_limit_unlimited("five_hour")
    check("1. the marker replaces the stale reading, the week stays",
          on_disk() == {"five_hour": UNLIMITED,
                        "seven_day": STALE["seven_day"]})
    signals.set_rate_limit("five_hour", 0.2, 1798500000)
    check("1. a later reading replaces the marker",
          on_disk() == {"five_hour": {"utilization": 0.2,
                                      "resets_at": 1798500000},
                        "seven_day": STALE["seven_day"]})


def t2_todays_report():
    disk, mem, asked = pull(usage_report({"five_hour": None,
                                          "seven_day": WEEK}))
    want = {"five_hour": UNLIMITED, "seven_day": WEEK_ON_BUS}
    check("2. today's report asked the CLI once", asked == ASKED)
    check("2. five_hour null -> unlimited, the stale 0.96 is gone",
          disk == want)
    check("2. ...and the in-memory merge agrees", mem == want)


def t3_missing_or_empty_dict():
    want = {"five_hour": UNLIMITED, "seven_day": WEEK_ON_BUS}
    disk, _, _ = pull(usage_report({"seven_day": WEEK}))
    check("3. five_hour missing reads as null", disk == want)
    disk, _, _ = pull(usage_report({"five_hour": {}, "seven_day": WEEK}))
    check("3. five_hour {} reads as null", disk == want)


def t4_mirror():
    disk, _, _ = pull(usage_report({"five_hour": FIVE, "seven_day": None}))
    check("4. seven_day empty, five_hour filled -> seven_day unlimited",
          disk == {"five_hour": FIVE_ON_BUS, "seven_day": UNLIMITED})


def t5_every_window_empty():
    for label, answer in (
            ("rate_limits {}", {"rate_limits": {}}),
            ("rate_limits null, not available",
             usage_report({}, available=False)),
            ("both windows null",
             usage_report({"five_hour": None, "seven_day": None})),
            # not a window at all, so not "filled in" either
            ("five_hour null, seven_day malformed",
             usage_report({"five_hour": None, "seven_day": "lots"}))):
        disk, mem, asked = pull(answer)
        check(f"5. {label}: the report was asked for", asked == ASKED)
        check(f"5. {label}: nothing written, the old readings stay",
              disk == STALE and mem == STALE)


def t6_both_filled():
    disk, _, _ = pull(usage_report({"five_hour": FIVE, "seven_day": WEEK}))
    check("6. both filled -> two readings, no marker",
          disk == {"five_hour": FIVE_ON_BUS, "seven_day": WEEK_ON_BUS})


def t7_off_or_failing():
    old = CFG.get("show_usage")
    CFG["show_usage"] = False
    try:
        disk, _, asked = pull(usage_report({"five_hour": None,
                                            "seven_day": WEEK}))
        check("7. show_usage off: the CLI is never asked", asked == [])
        check("7. show_usage off: nothing written", disk == STALE)
    finally:
        CFG["show_usage"] = old
    disk, _, asked = pull(RuntimeError("get_usage is not supported"))
    check("7. a failing request was made", asked == ASKED)
    check("7. a failing request writes nothing", disk == STALE)


def t8_never_raises():
    seed(STALE)
    signals._RATE_LIMIT_FILE = TMP       # a directory: cannot be opened
    try:
        signals.set_rate_limit_unlimited("five_hour")
        ok = True
    except Exception:
        ok = False
    finally:
        signals._RATE_LIMIT_FILE = PATH
    check("8. an unwritable path never raises", ok)
    seed(STALE)
    signals.set_rate_limit_unlimited("")
    check("8. an empty window name writes nothing",
          on_disk() == STALE and signals._rate_limits == STALE)


def main():
    old = CFG.get("show_usage")
    CFG["show_usage"] = True
    try:
        for t in (t1_marker_replaces_and_is_replaced, t2_todays_report,
                  t3_missing_or_empty_dict, t4_mirror,
                  t5_every_window_empty, t6_both_filled,
                  t7_off_or_failing, t8_never_raises):
            try:
                t()
            except Exception:
                print(f"  FAIL {t.__name__} raised:")
                traceback.print_exc()
                failures.append(f"{t.__name__} raised")
    finally:
        CFG["show_usage"] = old

    print()
    if failures:
        print(f"FAILED: {len(failures)}")
        for f in failures:
            print("  - " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
