# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The signal bus — tiny files any other program can watch.

The voice line leaves notes; faces read the notes. That one dumb trick
is the whole integration surface:

  .voice_state        idle | listening | thinking | speaking
  .voice_waveform     JSON {ts, samples: [64 floats]} while audio plays
  .voice_loading_pid  exists while the thinking sound is playing
  .voice_heartbeat    unix time as text, rewritten every ~2 s while the
                      voice line is alive (stale or missing = dead/hung)
  .voice_activity     JSON {ts, turn_started, line} — what the agent is
                      doing RIGHT NOW during a turn ("Read: foo.py");
                      deleted when the turn ends
  .voice_rate_limits  JSON {window: {utilization, resets_at}}, or
                      {window: {"unlimited": true}} for a window the
                      plan does not limit — only written when
                      show_usage is on
  .voice_unspoken     JSON lines {ts, origin, reason, what, partial,
                      text} — agent text that was NOT spoken (cut off,
                      capped, background news while it was switched
                      off, left at shutdown). Appended; trimmed to the
                      newest 200 lines once it passes 256 KB
  .voice_heard        JSON lines {ts, task_id, label} — background news
                      that was spoken TO THE END (cut off, capped, never
                      spoken: no line). task_id is the CLI's task id,
                      which for a background agent is its agent id.
                      Appended; trimmed to the newest 500 lines once it
                      passes 64 KB
  .voice_permission   JSON {ts, id, tool, what, detail, from_bg} while a permission prompt waits; removed when it is answered, times out or is spoken over
  .voice_call         JSON {ts, device, started} while a phone call is live
  .voice_guest_request JSON {ts, id, transcript} while a guest's action
                      request waits for Joe's tap (one at a time)
  .voice_guest_feed   JSON lines {ts, who, text} plus "voice": "Voice N"
                      on a guest's own line: the call's guest
                      conversation; emptied at boot and at each call
                      start, newest 200 lines kept, removed at
                      heartbeat_stop()
  .voice_kid_mode     JSON {on, ts} once kid mode is tapped on or off
                      during a call; no file means off. Removed at
                      hang-up, at boot and at heartbeat_stop()
  .voice_voiceprint   JSON {ts, enrolled, model, desk_samples,
                      car_samples, window}: the voiceprint's status,
                      never the vector

Written to signals_dir (default: the repo root). Visualizers built on
this contract just work. The heartbeat and activity files are how a face
tells "thinking hard" from "process dead": state says thinking either
way, only the heartbeat keeps ticking in the first case.

THE BAREHANDS SEAM: set barehands_state_dir in backtalk.json to a
barehands checkout's state/ folder and the same signals are mirrored in
its format (state/state as a bare word, state/wave.json normalized
0..1) — the on-screen ring becomes your agent's face with zero glue.

Every write is wrapped: the bus must never crash the voice line.
"""
import asyncio
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

from backtalk.config import CFG

_DIR = CFG["signals_dir"]
_STATE_FILE = os.path.join(_DIR, ".voice_state")
_WAVEFORM_FILE = os.path.join(_DIR, ".voice_waveform")
_LOADING_PID_FILE = os.path.join(_DIR, ".voice_loading_pid")
_HEARTBEAT_FILE = os.path.join(_DIR, ".voice_heartbeat")
_ACTIVITY_FILE = os.path.join(_DIR, ".voice_activity")
_DIRECTION_FILE = os.path.join(_DIR, ".voice_direction")
_REPLY_DONE_FILE = os.path.join(_DIR, ".voice_reply_done")
_RATE_LIMIT_FILE = os.path.join(_DIR, ".voice_rate_limits")
_UNSPOKEN_FILE = os.path.join(_DIR, ".voice_unspoken")
_UNSPOKEN_MAX_BYTES = 256 * 1024
_UNSPOKEN_KEEP_LINES = 200
_HEARD_FILE = os.path.join(_DIR, ".voice_heard")
_HEARD_MAX_BYTES = 64 * 1024
_HEARD_KEEP_LINES = 500
_PERMISSION_FILE = os.path.join(_DIR, ".voice_permission")
_GUEST_REQUEST_FILE = os.path.join(_DIR, ".voice_guest_request")
_GUEST_FEED_FILE = os.path.join(_DIR, ".voice_guest_feed")
_GUEST_FEED_KEEP_LINES = 200
_CALL_FILE = os.path.join(_DIR, ".voice_call")
_KID_MODE_FILE = os.path.join(_DIR, ".voice_kid_mode")
_VOICEPRINT_FILE = os.path.join(_DIR, ".voice_voiceprint")

_BH = CFG.get("barehands_state_dir") or ""
_BH_STATE = os.path.join(_BH, "state") if _BH else ""
_BH_WAVE = os.path.join(_BH, "wave.json") if _BH else ""

_THINKING_SOUND = CFG.get("thinking_sound") or ""

# 0-100. Clamped, because a typo here used to mean a player flag that
# either did nothing or blew the speakers out. 0 means silent, and
# static_start() short-circuits on it rather than spawning a muted
# process every single turn.
try:
    _THINKING_VOLUME = int(CFG.get("thinking_volume", 35))
except (TypeError, ValueError):
    _THINKING_VOLUME = 35
_THINKING_VOLUME = max(0, min(100, _THINKING_VOLUME))

_WAVEFORM_MIN_INTERVAL = 1.0 / 15   # ~15 writes/sec is plenty for 60fps reads
_last_waveform_write = 0.0
_static_proc: subprocess.Popen | None = None


_state_listeners: list = []
_state_listeners_lock = threading.Lock()


def on_state(cb):
    """Call cb(name) on every set_state (a live phone call forwards
    {"state": S} frames this way). Returns a remover; calling it twice
    is harmless. A listener that raises is dropped, never fatal."""
    with _state_listeners_lock:
        _state_listeners.append(cb)

    def remove():
        with _state_listeners_lock:
            if cb in _state_listeners:
                _state_listeners.remove(cb)
    return remove


def set_state(name: str):
    """Write the state. Never raises — the show must go on."""
    try:
        with open(_STATE_FILE, "w") as f:
            f.write(name)
    except OSError:
        pass
    if _BH_STATE:
        try:
            with open(_BH_STATE, "w") as f:
                f.write(name)
        except OSError:
            pass
    with _state_listeners_lock:
        listeners = list(_state_listeners)
    for cb in listeners:
        try:
            cb(name)
        except Exception:
            with _state_listeners_lock:
                if cb in _state_listeners:
                    _state_listeners.remove(cb)


def feed_waveform(pcm: np.ndarray):
    """Feed one PCM block (int16) — throttled, downsampled to 64 points.

    Also re-asserts state="speaking" on the same throttle: this only runs
    while the mouth is audibly playing, so the bus self-heals within
    ~70ms if a stray writer stomps the state mid-speech. (That self-heal
    rule once closed a bug that took a whole evening to find.)"""
    global _last_waveform_write
    if pcm.size == 0:
        return
    now = time.time()
    if now - _last_waveform_write < _WAVEFORM_MIN_INTERVAL:
        return
    _last_waveform_write = now
    try:
        idx = np.linspace(0, pcm.size - 1, 64).astype(int)
        raw = pcm[idx].astype(float)
        with open(_WAVEFORM_FILE, "w") as f:
            f.write(json.dumps({"ts": now, "samples": raw.tolist()}))
        if _BH_WAVE:
            norm = np.clip(np.abs(raw) / 32768.0, 0.0, 1.0)
            with open(_BH_WAVE, "w") as f:
                f.write(json.dumps({"ts": now, "samples": norm.tolist()}))
    except (OSError, ValueError):
        pass
    set_state("speaking")


def direction(items):
    """Stage directions the agent wrote into its reply, published at the
    moment the audio carrying them starts playing.

    Your agent can emit `<<anything>>` inline and backtalk will never speak
    it. What the tag MEANS is deliberately not backtalk's business: it
    publishes the raw strings and something else decides. That is the whole
    reason this is a file and not a plugin API.

    The timing is the point, and it is the one part a watcher cannot do for
    itself: these fire when the sentence becomes AUDIBLE, not when the model
    generated it. A screen cue lands on the spoken word instead of seconds
    early. Never raises."""
    if not items:
        return
    try:
        with open(_DIRECTION_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time(), "directions": list(items)}))
    except OSError:
        pass


def reply_done():
    """One reply has finished speaking and its audio has fully drained.

    Distinct from the state going idle, which also happens in the gaps
    BETWEEN sentences of the same reply. Anything waiting for the agent to
    genuinely stop talking wants this rather than a state flicker. Never
    raises."""
    try:
        with open(_REPLY_DONE_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time()}))
    except OSError:
        pass


def unspoken(origin: str, reason: str, text: str, what=None,
             partial: bool = False):
    """Record agent text that reached the voice line but was not spoken.

    Nothing the agent says may vanish into the log alone: background
    news that arrived while speech was off, the rest of a reply the
    person cut off, sentences over the background cap, whatever was
    still queued at shutdown. Each lands here as one JSON line so a
    face can show it:

      {ts, origin, reason, what, partial, text}

    origin is "fg" (an answer to something asked) or "bg" (a turn
    nobody asked for). reason is one of: interrupted, silenced, capped,
    backlog, too_old, no_text, rebuild, brain_lost, shutdown,
    speech_off, call_dropped (a phone call ended or its line was lost
    while a reply to it was still playing or still coming: the rest is
    written here, never replayed on the PC speakers). partial marks the chunk that was playing when it was
    cut. what is the background job's short label ("Build the
    APK", backtalk/jobs.py), when known.

    Appended, and trimmed to the newest 200 lines once the file passes
    256 KB. Like every bus write, it never raises. Each record is also
    logged."""
    text = " ".join(str(text or "").split())
    try:
        from backtalk.vlog import log
        log(f"[floor] unspoken ({reason}): {text[:300]}"
            + (f"  [{what}]" if what and reason == "no_text" else ""))
    except Exception:
        pass
    try:
        rec = {"ts": time.time(), "origin": origin, "reason": reason,
               "what": what, "partial": bool(partial), "text": text}
        with open(_UNSPOKEN_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if os.path.getsize(_UNSPOKEN_FILE) > _UNSPOKEN_MAX_BYTES:
            with open(_UNSPOKEN_FILE, encoding="utf-8") as f:
                lines = f.readlines()
            with open(_UNSPOKEN_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines[-_UNSPOKEN_KEEP_LINES:])
    except Exception:
        pass


def heard(task_id, label=None):
    """Record that a background task's news was heard, spoken to the end.

    The floor calls this once per background turn whose every chunk
    finished playing, with nothing cut, capped or dropped (floor.py,
    _check_heard). A face uses it to tell news the person has heard
    from news they have not: jarvis-gui greys a heard agent's row and
    lets its "clear heard" button hide it, and never hides one that is
    not in here. One JSON line each:

      {ts, task_id, label}

    task_id is the CLI's task id (for a background agent, its agent
    id: the same id its transcript and its <task-notification> carry).
    label is the job's short name (backtalk/jobs.py), or null. An empty
    task id writes nothing. Appended, and trimmed to the newest 500
    lines once the file passes 64 KB. Like every bus write, it never
    raises."""
    if not task_id:
        return
    try:
        rec = {"ts": time.time(), "task_id": str(task_id),
               "label": label if label else None}
        with open(_HEARD_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if os.path.getsize(_HEARD_FILE) > _HEARD_MAX_BYTES:
            with open(_HEARD_FILE, encoding="utf-8") as f:
                lines = f.readlines()
            with open(_HEARD_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines[-_HEARD_KEEP_LINES:])
    except Exception:
        pass


def permission_waiting(prompt_id, tool, what, detail, from_bg):
    """A permission prompt is waiting on the person: publish it.

      {ts, id, tool, what, detail, from_bg}

    id is the prompt's id ("p-" + 12 hex), the handle a face answers it
    by. tool is the CLI tool name, what the short spoken description,
    detail the longer on-screen one, from_bg whether a background turn
    raised it. The file exists only while the prompt waits
    (permission_cleared removes it).

    Written atomically (temp file, then replace), unlike the other bus
    files: a torn read here could show a face the wrong prompt id, and
    the id is what an allow or deny is applied to. Like every bus
    write, it never raises."""
    try:
        rec = {"ts": time.time(), "id": str(prompt_id), "tool": str(tool),
               "what": str(what), "detail": str(detail),
               "from_bg": bool(from_bg)}
        tmp = _PERMISSION_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec))
        os.replace(tmp, _PERMISSION_FILE)
    except Exception:
        pass


def permission_cleared(prompt_id=None):
    """The prompt is over (answered, timed out, spoken over): remove it.

    With an id, removes the file only when it still holds THAT prompt,
    so a late clear for an old prompt cannot erase a newer one. An
    unreadable file counts as a match and is removed. With no id,
    removes whatever is there, plus any leftover temp file from a write
    that died before its replace. Never raises."""
    if prompt_id is None:
        try:
            os.remove(_PERMISSION_FILE + ".tmp")
        except Exception:
            pass
    try:
        if prompt_id is not None:
            try:
                with open(_PERMISSION_FILE, encoding="utf-8") as f:
                    if json.load(f).get("id") != prompt_id:
                        return
            except FileNotFoundError:
                return
            except Exception:
                pass                         # unreadable: remove it
        os.remove(_PERMISSION_FILE)
    except Exception:
        pass


def _write_atomic(path, rec):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec))
    os.replace(tmp, path)


def _clear_guarded(path, rec_id):
    """Shared by the id-guarded clears: with an id, remove the file only
    while it still holds that id (unreadable counts as a match); with no
    id, remove whatever is there plus a leftover temp file. Never raises."""
    if rec_id is None:
        try:
            os.remove(path + ".tmp")
        except Exception:
            pass
    try:
        if rec_id is not None:
            try:
                with open(path, encoding="utf-8") as f:
                    if json.load(f).get("id") != rec_id:
                        return
            except FileNotFoundError:
                return
            except Exception:
                pass
        os.remove(path)
    except Exception:
        pass


def guest_request_waiting(req_id, transcript):
    """A guest on the phone call asked for an action: publish it.

      {ts, id, transcript}

    id is "g-" + 12 hex, the handle approve_guest / reject_guest answer
    by. Written atomically like .voice_permission. Never raises."""
    try:
        _write_atomic(_GUEST_REQUEST_FILE,
                      {"ts": time.time(), "id": str(req_id),
                       "transcript": str(transcript)})
    except Exception:
        pass


def guest_request_cleared(req_id=None):
    """Remove the guest request (id-guarded, like permission_cleared)."""
    _clear_guarded(_GUEST_REQUEST_FILE, req_id)


def guest_feed(who, text, voice=None):
    """Append one line {ts, who, text} (plus "voice": "Voice N" when the
    call gave the speaker an anonymous label) to the call's guest feed,
    trimmed to the newest 200 lines. Never raises."""
    try:
        rec = {"ts": time.time(), "who": str(who), "text": str(text)}
        if voice:
            rec["voice"] = str(voice)
        with open(_GUEST_FEED_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        with open(_GUEST_FEED_FILE, encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) > _GUEST_FEED_KEEP_LINES:
            with open(_GUEST_FEED_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines[-_GUEST_FEED_KEEP_LINES:])
    except Exception:
        pass


def guest_feed_reset():
    """Empty the guest feed (each call start). Never raises."""
    try:
        with open(_GUEST_FEED_FILE, "w", encoding="utf-8"):
            pass
    except Exception:
        pass


def call_live(device, started):
    """A phone call is live: {ts, device, started}. Atomic. Never raises."""
    try:
        _write_atomic(_CALL_FILE, {"ts": time.time(), "device": str(device),
                                   "started": float(started)})
    except Exception:
        pass


def call_cleared():
    """The call is over: remove .voice_call. Never raises."""
    _clear_guarded(_CALL_FILE, None)


def kid_mode_set(on):
    """Kid mode on the live call, for the GUI and the phone to show:
    {on, ts}. Atomic. No file means off (every call starts off). Only
    the kid_mode inbox control (a tap) gets here. Never raises."""
    try:
        _write_atomic(_KID_MODE_FILE, {"on": on is True, "ts": time.time()})
    except Exception:
        pass


def kid_mode_cleared():
    """Remove .voice_kid_mode (call end, boot). Never raises."""
    _clear_guarded(_KID_MODE_FILE, None)


def voiceprint_status(rec: dict):
    """The voiceprint's status, never its vector: {ts, enrolled, model,
    desk_samples, car_samples, window}. Only those keys are copied, so a
    record carrying centroids can never leak one onto the bus. Atomic.
    Never raises."""
    try:
        win = rec.get("window")
        if isinstance(win, dict):
            win = {"stage": str(win.get("stage")),
                   "until": float(win.get("until"))}
        else:
            win = None
        model = rec.get("model")
        _write_atomic(_VOICEPRINT_FILE, {
            "ts": time.time(),
            "enrolled": rec.get("enrolled") is True,
            "model": None if model is None else str(model),
            "desk_samples": int(rec.get("desk_samples") or 0),
            "car_samples": int(rec.get("car_samples") or 0),
            "window": win})
    except Exception:
        pass


_rate_limits: dict = {}


def set_rate_limit(window: str, utilization, resets_at):
    """One usage window's reading — how much of the plan is spent.

    Merged rather than replaced, because the reading arrives one window
    at a time and a face wants to draw both at once. `utilization` is a
    0..1 fraction (or None when the window has not reported a number
    yet, which is a real state and not an error); `resets_at` is a unix
    epoch. A window the plan does not limit gets the marker from
    set_rate_limit_unlimited below instead.

    NOTHING CALLS THIS UNLESS show_usage IS ON. That is a privacy
    default, not a performance one: this is the account holder's own
    spend, and it renders on a face that may well be pointed at a
    camera. It never appears without being asked for. (Community fix,
    ai-visualizer issue #1.)

    Never raises."""
    if not window:
        return
    _put_rate_limit(window, {"utilization": utilization,
                             "resets_at": resets_at})


def set_rate_limit_unlimited(window: str):
    """One usage window the plan does not limit: {"unlimited": true}.

    The marker REPLACES the window's entry. Without it, the merge above
    kept the last reading of a window the report had stopped carrying:
    on 2026-12-28 Joe's plan dropped the five-hour limit and the Jarvis
    app sat on a five-hour 96% that no longer existed. A later real
    reading replaces the marker the same way. Deciding that a window is
    unlimited is the caller's job (brain._pull_rate_limits); this only
    records it. Same show_usage rule as set_rate_limit. Never raises."""
    if not window:
        return
    _put_rate_limit(window, {"unlimited": True})


def _put_rate_limit(window: str, entry: dict):
    _rate_limits[window] = entry
    try:
        with open(_RATE_LIMIT_FILE, "w") as f:
            f.write(json.dumps(_rate_limits))
    except OSError:
        pass


def _player_cmd(path: str) -> list[str] | None:
    # afplay takes a 0-1 float, ffplay a 0-100 int. aplay and paplay take
    # no volume flag at all, so on those two the setting only works as an
    # on/off switch (static_start() handles the 0 case for everyone).
    if sys.platform == "darwin":
        return ["afplay", "-v", f"{_THINKING_VOLUME / 100:.2f}", path]
    for cand in ("ffplay", "aplay", "paplay"):
        from shutil import which
        if which(cand):
            if cand == "ffplay":
                return ["ffplay", "-nodisp", "-autoexit", "-loglevel",
                        "quiet", "-volume", str(_THINKING_VOLUME), path]
            return [cand, path]
    return None


def static_start():
    """Optional thinking sound — plays while the brain works."""
    global _static_proc
    if not _THINKING_SOUND or not _THINKING_VOLUME:
        return
    if not os.path.exists(_THINKING_SOUND):
        return
    static_stop()
    cmd = _player_cmd(_THINKING_SOUND)
    if not cmd:
        return
    try:
        _static_proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(_LOADING_PID_FILE, "w") as f:
            f.write(str(_static_proc.pid))
    except OSError:
        _static_proc = None


def static_stop():
    global _static_proc
    if _static_proc is not None:
        try:
            _static_proc.terminate()
        except OSError:
            pass
        _static_proc = None
    try:
        os.remove(_LOADING_PID_FILE)
    except OSError:
        pass


# ---- THE HEARTBEAT: .voice_heartbeat
# Content: the current unix time as text (e.g. "1787702400.12"), rewritten
# every ~2 s for as long as the voice line is alive. A face that sees it
# older than a few seconds (ai-visualizer uses 6) shows the link as LOST.
# It rides the asyncio loop ON PURPOSE: a loop wedged in a sync call
# stops beating, so "hung" reads as dead — that is the signal we want.
# Falls back to a daemon thread only if no loop is running. Removed on
# heartbeat_stop() so a clean exit reads LOST at once, not 6 s later.
_HEARTBEAT_INTERVAL = 2.0
_hb_task: asyncio.Task | None = None
_hb_thread: threading.Thread | None = None
_hb_stop_evt = threading.Event()
# Called on every beat (heartbeat_start's on_tick): housekeeping that
# rides the pulse, e.g. expiring an unanswered guest request card.
_hb_tick = {"fn": None}


def _beat():
    try:
        with open(_HEARTBEAT_FILE, "w") as f:
            f.write(f"{time.time():.2f}")
    except OSError:
        pass
    fn = _hb_tick["fn"]
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


async def _heartbeat_loop():
    try:
        while True:
            _beat()
            await asyncio.sleep(_HEARTBEAT_INTERVAL)
    except asyncio.CancelledError:
        pass


def _heartbeat_thread():
    while not _hb_stop_evt.wait(_HEARTBEAT_INTERVAL):
        _beat()


def heartbeat_start(on_tick=None):
    """Start the pulse. Never raises; calling it twice is a no-op.
    on_tick() runs on every beat (a failure is swallowed)."""
    global _hb_task, _hb_thread
    if on_tick is not None:
        _hb_tick["fn"] = on_tick
    if (_hb_task and not _hb_task.done()) or \
            (_hb_thread and _hb_thread.is_alive()):
        return
    _beat()
    try:
        _hb_task = asyncio.get_running_loop().create_task(
            _heartbeat_loop())
    except RuntimeError:                     # no loop here: thread it
        _hb_stop_evt.clear()
        _hb_thread = threading.Thread(target=_heartbeat_thread,
                                      daemon=True)
        _hb_thread.start()
    except Exception:
        pass


def heartbeat_stop():
    """Stop the pulse and remove the file. Never raises."""
    global _hb_task, _hb_thread
    if _hb_task is not None:
        try:
            _hb_task.cancel()
        except Exception:
            pass
        _hb_task = None
    if _hb_thread is not None:
        _hb_stop_evt.set()
        _hb_thread = None
    _hb_tick["fn"] = None
    for path in (_HEARTBEAT_FILE, _ACTIVITY_FILE, _PERMISSION_FILE,
                 _PERMISSION_FILE + ".tmp", _GUEST_REQUEST_FILE,
                 _GUEST_REQUEST_FILE + ".tmp", _CALL_FILE,
                 _CALL_FILE + ".tmp", _KID_MODE_FILE,
                 _KID_MODE_FILE + ".tmp", _VOICEPRINT_FILE,
                 _VOICEPRINT_FILE + ".tmp", _GUEST_FEED_FILE,
                 _GUEST_FEED_FILE + ".tmp"):
        try:
            os.remove(path)
        except OSError:
            pass


# ---- THE ACTIVITY LINE: .voice_activity
# Content: JSON {"ts": <unix float>, "turn_started": <unix float>,
#                "line": "<short text>"}
# Exists only while a turn is in flight. turn_begin() opens it (line
# "working"), activity("Read: foo.py") rewrites the line per tool call
# keeping turn_started, turn_end() deletes it. A face shows the line as
# a ticker and turn_started as an elapsed clock; the server-side age of
# ts says how long the agent has sat on one tool call.
_turn_started = 0.0


def _write_activity(line: str):
    try:
        with open(_ACTIVITY_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time(),
                                "turn_started": _turn_started,
                                "line": line}))
    except (OSError, ValueError, TypeError):
        pass


def turn_begin():
    """A user turn starts: reset the elapsed clock, open the file."""
    global _turn_started
    _turn_started = time.time()
    _write_activity("working")


def activity(line: str):
    """What the agent is doing right now (one short line, no prefix).
    Outside a turn (warmup, resume recap) the clock starts here."""
    global _turn_started
    if not _turn_started:
        _turn_started = time.time()
    line = " ".join(str(line or "").split())[:120]
    _write_activity(line)


def turn_end():
    """The turn is over (answered, cancelled, or failed): clear it."""
    global _turn_started
    _turn_started = 0.0
    try:
        os.remove(_ACTIVITY_FILE)
    except OSError:
        pass
