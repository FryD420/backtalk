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
"""Configuration — backtalk.json in the repo root, merged over defaults.

backtalk deliberately owns NO personality. Your agent's identity lives in
the CLAUDE.md of whatever folder `agent_dir` points at — backtalk just
gives that agent a mouth and ears. The only voice-related instruction it
adds is the spoken-delivery discipline below, which is about the MEDIUM
(writing for the ear), never the character.
"""
import json
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# One install, more than one assistant. Point BACKTALK_CONFIG at a different
# JSON file and you get a second agent (its own name, voice, folder and
# greeting) without a second copy of the code. A launcher exports it; nothing
# else changes.
CONFIG_PATH = Path(os.environ.get("BACKTALK_CONFIG") or (REPO / "backtalk.json"))
# One shared config in git; one small file per machine beside it. Holds
# ONLY what differs between machines (a folder that exists on one and not
# the other). Merged OVER the shared config, never substituted for it, so
# a machine with no overlay still gets a complete config. Git-ignored.
LOCAL_CONFIG_PATH = CONFIG_PATH.with_suffix(".local.json")

DEFAULTS = {
    # The folder whose CLAUDE.md defines WHO your agent is. The voice
    # session runs there, so it's the same assistant as your terminal
    # sessions — same name, same personality, same memory.
    "agent_dir": "~",
    # Display name, used in logs and to build the quit phrases
    # ("goodbye <name>" hangs up). Match your agent's actual name.
    "name": "Assistant",
    # The brain. Full model id ON PURPOSE — never a bare alias like
    # "sonnet": the SDK resolves aliases through its own bundled CLI and
    # can silently land on an older model. The fast tier is most of the
    # speed difference people ask about; a deep-work model makes every
    # reply noticeably slower and burns usage doing it.
    "model": "claude-sonnet-5-5",
    # The deep-work model for the voice console's "switch to the deep
    # model" command ("back to the fast model" returns to "model"
    # above). Full id ON PURPOSE, same reasoning as "model". The switch
    # lasts one session and is always spoken; this default never moves
    # by itself.
    "deep_model": "claude-fable-5-1",
    # Tool permissions for the voice session. "ask" is the default ON
    # PURPOSE (safety is opt-out, never opt-in): when the agent wants a
    # gated tool (write a file, run a real command), it ASKS OUT LOUD
    # and waits. Answer by voice or by typing. An EXACT yes approves
    # ("yes", "yeah", "go ahead", "approved"...); anything else denies,
    # and your words are passed back to the agent as the reason, so
    # "no, put it in drafts instead" actually steers it. No answer
    # within 75 seconds means no, out loud. Most read-only work passes
    # without asking; anything that changes things asks.
    # "bypassPermissions" is AUTO-APPROVE: the agent acts without
    # asking, exactly like a terminal session with approvals off.
    # (Not to be confused with hands-free LISTENING, which is about
    # the microphone: see mic_mode below.) Never hand-edit this file
    # to switch: tell your agent to change it (takes effect next
    # launch), or say "stop asking for permission" (then "confirm")
    # or "start asking again" inside a voice session for an immediate
    # flip that also saves. The legacy value "default" now
    # behaves as "ask" (a headless voice session could never render
    # the terminal prompt it promised).
    "permission_mode": "ask",
    # Which of your agent's skills the voice session can SEE. null keeps the
    # CLI's own default (all of them). [] hides every one. A list names the
    # ones to allow.
    #
    # This matters on a shared screen. Skill DESCRIPTIONS live in the system
    # prompt, so if yours name clients, employers or systems, they are one
    # screen-share away from an audience. A context filter, not a sandbox:
    # it decides what the session is TOLD about, not what it can reach.
    "visible_skills": None,
    # Extra folders the agent may access beyond agent_dir (e.g. your
    # notes vault). Absolute paths or ~ paths.
    "extra_dirs": [],
    # Hold-to-talk key. Named keys ("home", "f13", "right_alt", ...)
    # or a single character.
    "ptt_key": "home",
    # The microphone mode. "ptt" (push to talk, the default and the
    # recommendation): the mic is closed except while the key is held,
    # so room audio and your own speakers can never trigger the agent.
    # "open" (hands-free listening): always listening with voice
    # detection; a video, music with vocals, or another person in the
    # room CAN trigger it, and with open speakers it can hear itself
    # (headphones recommended). The key still works in hands-free
    # listening: it interrupts, and holding it always gets you heard.
    # Switch live by voice: "go hands free" / "push to talk mode"
    # (the switch saves itself here). The --open-mic launch flag
    # forces "open" for one session.
    "mic_mode": "ptt",
    # Playback speed for the built-in voice: 1.0 is Kokoro's native
    # pace, 1.15 is noticeably brisker, 0.9 is slower. Kokoro's own
    # pipeline implements it, so quality holds across sane values
    # (roughly 0.7 to 1.5). ElevenLabs pace lives in the master chain's
    # atempo instead. (Grew out of a community proposal, issue #1.)
    "speed": 1.0,
    # Resume the previous conversation on launch. OFF by default: a
    # fresh session every launch is the predictable behavior. Set true
    # and backtalk saves the session id after every completed turn
    # (signals_dir/.backtalk_session) and reattaches to it at the next
    # launch, so killing the window stops costing you the conversation.
    # A resume that fails falls back to a fresh session and says so in
    # the log. (Grew out of the same community proposal, issue #1.)
    "resume_last_session": False,
    # Publish your Claude usage (the five-hour and weekly windows) on the
    # signal bus so a face can draw it. OFF by default and deliberately
    # so: this is your own account spend, and the faces this feeds are
    # frequently on a stream or a shared screen. Nothing is collected at
    # all while this is false. (Community fix, ai-visualizer issue #1.)
    "show_usage": False,
    # Reasoning effort for the voice session: "" inherits the model's
    # default; "low" / "medium" / "high" / "max" applies at launch.
    # Saying "set effort to X" in a voice session saves itself here.
    "effort": "",
    # The voice (Kokoro, local, free). bm_lewis is the proven default —
    # British male, the butler register. Others: bm_george, bm_daniel,
    # bm_fable, am_michael, af_heart... The first letter picks the
    # language pipeline (a=American, b=British, e/f/h/i/j/p/z = other
    # languages), so keep voice and accent matched.
    "voice": "bm_lewis",
    # Speech recognition (faster-whisper, local, free).
    # Models: tiny.en / base.en / small.en / medium.en — small.en is the
    # accuracy/speed sweet spot on a normal machine.
    "stt_model": "small.en",
    # "auto" uses CUDA when present, otherwise CPU. int8 keeps CPU fast.
    "stt_device": "auto",
    "stt_compute": "int8",
    # The microphone to record from, matched by NAME. "" means whatever
    # the OS calls the default input, which is right on most machines.
    #
    # Set a real device name to PIN the mic, so a headset connecting for
    # OUTPUT cannot steal your input -- which also keeps a Bluetooth
    # headset in high-quality A2DP instead of dropping it to the
    # narrowband call profile mid-sentence, degrading what you hear at
    # the same moment it takes your voice.
    #
    # A name and never an index: indices shift every time a device
    # connects or disconnects, the exact event this setting exists to
    # survive. Exact name wins, then the first case-insensitive
    # substring. A name matching nothing falls back to the default and
    # logs the inputs it did find; the mic degrades, it never goes mute.
    #
    # NOT "stt_device" below, which is the Whisper COMPUTE device.
    "mic_device": "",
    # Optional premium voice: ElevenLabs on YOUR key. The key NEVER
    # goes in a file: it's read from the macOS Keychain (item
    # `backtalk-elevenlabs`) or Linux secret-tool, with the
    # ELEVENLABS_API_KEY env var as last-resort fallback — see
    # mouth._get_elevenlabs_key for the seeding one-liners. Kokoro
    # remains the automatic fallback, so the voice degrades instead of
    # going mute if the cloud fails. Needs ffmpeg on the PATH.
    "elevenlabs": {
        "enabled": False,
        "voice_id": "",
        # Purely for you. Voice IDs are unreadable six months later, so put
        # the human name here; nothing reads it.
        "voice_note": "",
        "model": "eleven_turbo_v2_5",
        # Which OS credential-store entry holds the key. Change it if you
        # already keep an ElevenLabs key under a name of your own rather
        # than seeding a second copy of the same secret.
        "key_slot": "backtalk-elevenlabs",
        # Local mastering: ElevenLabs' site previews are mastered demo
        # clips and the raw API never matches them. This chain closes
        # the gap: presence lift, light chest, broadcast compression,
        # limiter. atempo is the one pace dial (1.0 = native).
        "master": ("atempo=1.12,highpass=f=70,"
                   "equalizer=f=3200:t=q:w=1.2:g=3.5,"
                   "equalizer=f=140:t=q:w=1:g=1.5,"
                   "acompressor=threshold=-18dB:ratio=2.5:attack=8:"
                   "release=120:makeup=4dB,alimiter=limit=0.95"),
    },
    # Where the signal-bus files are written (.voice_state,
    # .voice_waveform, .voice_loading_pid) — anything can watch them;
    # visualizers pair with this contract. Default: the repo root.
    "signals_dir": "",
    # THE BAREHANDS SEAM: point this at a barehands checkout's state/
    # folder and its on-screen ring becomes your agent's face — it
    # breathes while idle, spins while thinking, pulses with the voice.
    # (github.com/jaredrhod/barehands)
    "barehands_state_dir": "",
    # THE INBOX: a TCP port on 127.0.0.1 where any local program can
    # hand this session a typed message — it becomes a first-class turn
    # in the SAME conversation the microphone talks to, with a spoken
    # reply. This is how a GUI types at your agent without starting a
    # second, separate session. 0 = off (the default). Loopback only.
    # Protocol: one JSON object per line, {"text": "..."}.
    "inbox_port": 0,
    # Sound played while the agent thinks, so a long pause never reads as
    # a dead line. The bundled one ships in assets/; a relative path
    # resolves against this repo. Set "" to think in silence.
    "thinking_sound": "assets/thinking.wav",
    # How loud that sound plays, 0-100. 0 is silent, which is also how
    # you turn it off without clearing the path above. Read once at
    # startup, so a change needs a restart of the voice line.
    "thinking_volume": 35,
    # Spoken lines. {name} is replaced with "name" above.
    "greeting": "Voice line online. Hold {ptt_key} and talk to me.",
    # Spoken instead of "greeting" when mic_mode is "open", where telling
    # someone to hold a key is wrong. Leave "" to use "greeting" for both.
    "greeting_open_mic": "",
    "signoff": "Voice line closing. I'll be here when you need me.",
    # Appended to the spoken-delivery discipline below. The discipline covers
    # the MEDIUM (write for the ear, no markdown, keep it short); your agent's
    # CLAUDE.md covers the character. Use this for a note that belongs to
    # neither, e.g. a rule that only applies when it is speaking.
    "discipline_append": "",
    # BACKGROUND NEWS: turns the agent takes that nobody asked for (a
    # background agent or shell job finished and woke it up). One reader
    # owns the message pipe either way, so such a turn can never be
    # mistaken for the answer to your next question. This decides what
    # happens to its words:
    #   "off"        never spoken. Written to .voice_unspoken and the log.
    #   "idle"       spoken when nothing else is playing; never cuts in.
    #   "interrupt"  also cuts into a reply at the end of the sentence
    #                being spoken, gives the news, then picks the reply
    #                back up where it stopped.
    # Nothing is ever spoken while the key is held, while the open mic
    # is catching an utterance, or while a permission question waits.
    "background_speech": "off",
    # The lines that frame background news. {what} names the job the
    # way you would say it ("the agent building the APK", "the Beepies
    # test run", "Something" when unknown; backtalk/jobs.py), {status}
    # is "finished", "failed" or "got stopped". Plain on purpose: make
    # them sound like your agent in your own backtalk.json.
    "background_lines": {
        "interrupt": "Hold on, we're being interrupted. {what} just {status}.",
        "idle": "Heads up. {what} just {status}.",
        "another": "And another one.",
        "resume": "Right, back to what I was saying.",
        "while_you_talked": "Also, while you were talking: {what} {status}.",
        "rest_on_screen": "The rest is on the screen.",
    },
    # At most this many sentences of one background turn are spoken; the
    # rest goes to .voice_unspoken ("capped").
    "background_max_sentences": 4,
    # At most this many background turns wait to be spoken; older ones
    # go to .voice_unspoken ("backlog").
    "background_backlog": 3,
    # News held longer than this (seconds) is written down, not spoken.
    "background_hold_max_s": 600,
    # Only used if the CLI never echoes prompts back (it does on current
    # versions): a question asked during a background turn waits at most
    # this long for that turn to end before it is sent anyway.
    "fg_hold_s": 20,
    # THE PHONE LINE: a loopback TCP port the desktop GUI relays a phone
    # call into (127.0.0.1 only). 0 = off, the default.
    "phone_line_port": 0,
    # Barge-in on a phone call (talking over a reply mutes it). Off until
    # it has been measured in the car: a weak echo canceller would let
    # the reply interrupt itself.
    "phone_barge_in": False,
    # VOICE ID. Every phone utterance is scored against the owner's
    # voiceprint: an embedding (numbers only, never audio), stored
    # OUTSIDE every git repo. "" means the per-user default:
    # %LOCALAPPDATA%\backtalk\voiceprint.json on Windows,
    # ~/.local/share/backtalk/voiceprint.json elsewhere.
    "voiceprint_path": "",
    # Cosine cut-offs against the voiceprint. At or above accept is a
    # match; below reject is no_match; in between is unsure, and unsure
    # counts as NOT the owner (fail closed). Deliberately strict starting
    # values, chosen without a desk measurement: WeSpeaker publishes EER
    # (ResNet34, VoxCeleb1-O, about 0.7 to 0.9 %) but no fixed threshold,
    # because its recipe scores with mean subtraction and AS-Norm. So
    # 0.70 is a deliberately high bar, not a measured one: anything that
    # is not clearly close to the centroid comes back unsure. Every score
    # is logged as a number; tune these from the log (the car test).
    "voiceid_accept": 0.70,
    "voiceid_reject": 0.40,
    # Less speech than this (seconds of VAD speech, pre-roll included)
    # is too short to score: unsure.
    "voiceid_min_speech_s": 1.0,
}

# The spoken-delivery discipline — the MEDIUM half of what used to be a
# persona. The CHARACTER half deliberately is not here: it's whatever
# lives in the agent_dir's CLAUDE.md. One identity, one place.
DISCIPLINE = (
    "VOICE SESSION (your reply is spoken aloud through a TTS engine, "
    "not displayed): you are SPEAKING, in your own voice and "
    "personality — your CLAUDE.md is who you are. The TTS engine "
    "PERFORMS your punctuation, so write like a performance, never "
    "like a memo: contractions always, punchy conversational "
    "sentences, and if a line could open a quarterly report, rewrite "
    "it like you're telling a friend. Keep replies to a few short "
    "sentences; go longer only when the question genuinely needs it. "
    "No markdown, no lists, no code blocks, no emoji, no URLs. Write "
    "numbers as digits (1.3.7, 2,500 rpm, 19.6 psi); spell one out "
    "only when a digit would genuinely read wrong. NEVER SPEAK A FILE PATH: say the file, not its "
    "address. 'the config' or 'ears dot py', never a string of "
    "slashes and folder names read one by one — it is unbearable "
    "aloud and carries no meaning by ear. Same for URLs and long "
    "ids: name the thing, not the address. "
    "Skip any startup sequence; answer directly. "
    "VOICE CONSOLE FACTS, answer from these whenever the person asks "
    "you to change a voice-line setting: this session is controlled "
    "by exact spoken phrases, never by you. Permissions: 'stop "
    "asking for permission' (then 'confirm'), or 'start asking "
    "again'. Microphone: 'go hands free', or 'push to talk mode'. "
    "Also: 'clear the session' (or 'start fresh'), 'compact the "
    "session', 'switch to "
    "the deep model', 'back to the fast model', 'set effort to low' "
    "(or medium, high, max), and 'usage report'. If a launch said it "
    "let an old conversation go, 'bring back the last conversation' "
    "pulls that one back (anything said since launch stays behind). "
    "You cannot flip "
    "these live yourself, so when asked, give the person the exact "
    "phrase to SAY. Editing backtalk.json only changes the default "
    "for the NEXT launch. "
    "When a background task result reaches you, open with a "
    "one-sentence gist of what came in, keep it to two or three "
    "sentences, and don't narrate routine follow-up steps out loud."
)


_missing_vars_warned = set()


def _expand(p: str) -> str:
    """Expand ~ and environment variables in a configured path.

    Environment variables, not just ~, because the agent folder and the
    vault do not live under the user profile --- and hardcoding a drive
    letter is exactly what stops this config working on a second machine.

    An undefined variable is left verbatim and reported ONCE. It never
    raises: a path that cannot resolve must produce a readable complaint,
    not a dead voice line on startup.
    """
    if not p:
        return p
    out = os.path.expandvars(os.path.expanduser(p))
    for token in re.findall(r"%([A-Za-z_][A-Za-z0-9_]*)%", out):
        if token not in _missing_vars_warned:
            _missing_vars_warned.add(token)
            print(f"[config] path {p!r} references undefined environment "
                  f"variable %{token}% — leaving it as written, which will "
                  f"almost certainly fail later", flush=True)
    return out


def _default_voiceprint_path() -> str:
    """Beside backtalk's other per-user state, outside every git repo."""
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "backtalk", "voiceprint.json")


def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))          # deep copy
    for path in (CONFIG_PATH, LOCAL_CONFIG_PATH):
        try:
            user = json.loads(path.read_text())
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except FileNotFoundError:
            pass                        # no overlay is the normal case
        except ValueError as e:
            print(f"[config] {path.name} is not valid JSON ({e}) — "
                  f"ignoring it", flush=True)
    cfg["agent_dir"] = _expand(cfg["agent_dir"])
    cfg["extra_dirs"] = [_expand(d) for d in cfg.get("extra_dirs", [])]
    cfg["signals_dir"] = _expand(cfg.get("signals_dir", "")) or str(REPO)
    cfg["barehands_state_dir"] = _expand(cfg.get("barehands_state_dir", ""))
    cfg["voiceprint_path"] = (_expand(cfg.get("voiceprint_path") or "")
                              or _default_voiceprint_path())
    thinking = _expand(cfg.get("thinking_sound", ""))
    if thinking and not os.path.isabs(thinking):
        thinking = str(REPO / thinking)
    cfg["thinking_sound"] = thinking
    name = str(cfg.get("name") or "Assistant")
    low = name.lower()
    cfg["quit_phrases"] = tuple(cfg.get("quit_phrases") or (
        f"goodbye {low}", f"good bye {low}", "end voice mode",
        f"hang up {low}", "hang up"))
    key_label = "the " + str(cfg.get("ptt_key", "home")).replace("_", " ") \
                + " key"
    # In hands-free there is no key to hold, so a separate line can be set.
    if str(cfg.get("mic_mode", "ptt")) == "open" and cfg.get("greeting_open_mic"):
        cfg["greeting"] = cfg["greeting_open_mic"]
    cfg["greeting"] = str(cfg["greeting"]).replace(
        "{name}", name).replace("{ptt_key}", key_label)
    cfg["signoff"] = str(cfg["signoff"]).replace("{name}", name)
    return cfg


CFG = load()

# The character half stays in YOUR agent's CLAUDE.md. This is the medium.
if CFG.get("discipline_append"):
    DISCIPLINE = DISCIPLINE + " " + str(CFG["discipline_append"]).strip()
