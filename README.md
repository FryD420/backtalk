# backtalk

> **Never used Claude Code?** Start at [jaredrhod.com](https://jaredrhod.com): pick your situation and it routes you to the right path.

**Runs on:** Claude Code only; the voice is built on Claude's agent SDK. The $20 Pro plan is enough.

Talk to your Claude Code agent out loud. Hold a key, say the thing, and it answers through your speakers in a real voice about a second later, with all its tools, your project context, and its own personality. Your AI finally has something to say back.

The hearing and the voice run local: free, offline models on your machine, no voice API keys, no per-word costs. The brain is the Claude Code you already have. On a Claude subscription, talking works like any other session and uses your plan's usage, with nothing extra to buy. This is the same voice loop I run every day, the one you see answering in about a second on my videos, shipped as working code so your agent's job is pointing it at your setup, not building it from scratch.

## What it does

- **Hold a key, talk, release.** Your words are transcribed locally and handed to a live Claude Code session. The reply is spoken sentence by sentence as it's generated, with first audio in about 1 to 2 seconds on warm turns. Prefer no button at all? **Hands-free listening** is one spoken sentence away ("go hands free"), and the key keeps working there as your interrupt.
- **It's YOUR agent talking.** The session runs in the folder whose CLAUDE.md defines your assistant: same name, same personality, same memory as your terminal sessions. backtalk has no personality of its own; it's a mouth and ears for whoever you already have. (No agent yet? The [ai-memory-vault](https://github.com/jaredrhod/ai-memory-vault) build ships with mine, Jarvis, ready to use.)
- **Talk over it.** Press the key while it's talking and it shuts up and listens. No headphones needed, because the mic only opens while you hold the key, so it never hears the speakers. Talking over it never kills work in progress: your words go into the turn it is already working on (the agent picks them up at its next step), background agents keep running, and whatever it was about to say lands in `.voice_unspoken` instead of being spoken over you. To actually stop what it's doing, say **"stop"** on its own (or "stop that", "cancel that", "never mind"); if background agents are running it first says how many would go with it and waits for a second "stop".
- **Type instead whenever you want.** Typing in the terminal is the same conversation, and the reply is still spoken.
- **It asks before it acts, in plain words.** When your agent wants to do something real, it asks out loud the way a person would ("I want to change a note in your vault called Recipes") and waits. An exact spoken yes approves; "details" reads you the exact command; anything else denies, with your words passed back as the reason, so "no, put that in drafts instead" actually steers it. Most read-only work passes without interrupting. Prefer auto-approve? Say "stop asking for permission" (or "turn off the permission prompts") and confirm; it changes its own config, and the first ask of every session reminds you the phrase exists.
- **The voice console.** Session control by voice, so you never go back to the keyboard: "clear the session", "compact the session", "switch to the deep model" / "back to the fast model", "set effort to low" (or medium, high, max; this one saves itself as your default), "usage report", "go hands free" / "push to talk mode" for the microphone, "stop asking for permission" / "start asking again" for approvals, and "bring back the last conversation" when a launch tells you it let an old one go. Exact phrases, spoken alone. (Credit where due: this grew out of a community member's own build shared in the Discord.)
- **It can pick up where it left off.** Set `"resume_last_session": true` in the config and every launch reattaches to your previous conversation instead of starting cold, so closing the window (or a crash) stops costing you the thread. On a reattached launch the agent opens by saying where you left off and asking whether to continue or start fresh; say "start fresh" (or "clear the session") to start over, or just keep talking. A conversation that has gone cold (older than four hours) is NOT replayed, because a cold replay of a big transcript is the most expensive request the launch can make and it can hang the whole thing; instead the agent starts fresh and says so out loud, and "bring back the last conversation" pulls the dropped one back if you wanted it after all. Off by default. And the built-in voice has a pace dial: `"speed"` in the config, 1.0 native, 1.15 brisker. (Credit where due: both grew out of a community proposal by aram-cloudstak.)
- **Background work never answers the wrong question.** Your agent can start background agents and jobs, and when one finishes it wakes the agent up. One reader owns the conversation's message stream and ties every answer to the question it belongs to, so a job's report never comes back as the reply to whatever you asked next. What happens to that news is your call with `"background_speech"`: `"off"` (the default) writes it down instead of saying it, `"idle"` says it when nothing else is playing ("Heads up. The build agent just finished."), and `"interrupt"` also cuts into a reply at the end of a sentence, gives the news, and picks the reply back up. It never talks over you while you hold the key, and anything it doesn't say lands in `.voice_unspoken` for a face to show.
- **A phone line, with voice ID.** Optional and off by default. A companion program on the same machine can relay a phone call into the one live session over a loopback-only socket (`phone_line_port`), so you talk to the same agent from a car with the screen off. Every utterance on the call is checked against your voiceprint; only your verified voice can make the agent do anything. See "The phone line" below.
- **Music ducks while it speaks** (Spotify, macOS) and comes back up after.
- **It thinks out loud.** While the agent works, you hear the processing sound from my videos, so a pause never reads as a dead line. Silence it with `"thinking_sound": ""` in the config.

## Install

```
git clone https://github.com/jaredrhod/backtalk
cd backtalk
./install.sh
```

The installer sets up a Python environment, the two local AI models (speech-to-text and the voice), and the one system library they need. First run downloads the models (about 1 GB total); everything after is instant. Prerequisites: [Claude Code](https://claude.com/claude-code) with a Claude subscription, and `uv` (the installer offers to install it).

**The easy way to configure it:** open this folder in Claude Code and say *"read backtalk.md and set me up."* The wizard picks your agent folder, your key, and your voice with you, then test-fires the whole loop.

**Already in a Claude Code session with your agent?** One sentence does the whole install: *"clone https://github.com/jaredrhod/backtalk.git, then read backtalk/backtalk.md and set me up."* Your agent runs the installer and the wizard for you.

**The manual way:** copy `backtalk.json.example` to `backtalk.json` (your copy is untracked, so updates never touch it), then edit it. Point `agent_dir` at the folder whose CLAUDE.md is your agent, set `name` to your agent's name, pick a `ptt_key`. Then:

```
./run.sh
```

Hold the key. Talk. Let go.

## Windows

Windows is the newest lane, and the setup runs through the wizard instead of the shell scripts (`install.sh` and `run.sh` are Mac and Linux). Open this folder in Claude Code and say *"read backtalk.md and set me up"*: the wizard installs uv, espeak-ng, the environment, and the models natively, then launches with `uv run python -m backtalk.main`. The ElevenLabs key lives in the `ELEVENLABS_API_KEY` environment variable on Windows for now (Credential Manager support is planned). Hit something rough? The Windows notes in `TROUBLESHOOTING.md` carry the known quirks, and issues are welcome.

## The voice

Two engines, and the setup wizard offers you both instead of quietly defaulting.

**Built-in (Kokoro), the free one.** Local, offline, no accounts, no per-word costs, and honestly a bit computer-sounding. The default voice is `bm_lewis`, a British male with exactly the butler register. Around 60 voices ship free; set `voice` in `backtalk.json` (the first letter picks the language: `a` is American, `b` is British, and there are Spanish, French, Hindi, Italian, Japanese, Portuguese, and Chinese voices too).

**ElevenLabs, the natural one.** The human-sounding voice most people actually want, on your own API key. The free tier is enough to audition it; day-to-day talking runs on the paid starter plan. The wizard walks the whole thing with you: account, key into the keychain, then an audition of real voices through backtalk's own mouth until one fits. Want the exact voice from my videos? It's called **Tarquin** in the ElevenLabs voice library: search it by name and you're done hunting. Under the hood it is: set `elevenlabs.enabled` and your `voice_id` in the config, and have `ffmpeg` installed. **The key never goes in a file.** On macOS, seed it into the Keychain once with `security add-generic-password -a "$USER" -s backtalk-elevenlabs -T /usr/bin/security -w` (it prompts for the secret) and backtalk reads it from there. Linux: `secret-tool store --label backtalk service backtalk-elevenlabs`. The `ELEVENLABS_API_KEY` environment variable works as a last resort, but an export in a shell profile is a plaintext key on disk; the keychain is the grown-up path. Kokoro stays wired in as the automatic fallback, so if the cloud fails the voice degrades instead of going mute, and `logs/backtalk.log` records why.

## Give it a face (optional)

backtalk writes tiny state files while it listens, thinks, and speaks, so anything can watch them and react in real time: `.voice_state`, `.voice_waveform`, `.voice_loading_pid`, plus `.voice_heartbeat` (unix time, rewritten every ~2 s while backtalk is alive — stale means dead or hung) and `.voice_activity` (JSON `{ts, turn_started, line}` naming what the agent is doing mid-turn, e.g. `Read: foo.py`; deleted when the turn ends), and `.voice_unspoken` (JSON lines `{ts, origin, reason, what, partial, text}`: agent text that was not spoken, such as background news while `background_speech` is off or the rest of a reply you cut off; trimmed to its newest 200 lines past 256 KB), and `.voice_heard` (JSON lines `{ts, task_id, label}`: one per background task whose news was spoken to the end; nothing for news that was cut off, capped, or never spoken. `task_id` is the CLI's task id, which for a background agent is its agent id, so a dashboard can match it to the agent's transcript; trimmed to its newest 500 lines past 64 KB), and `.voice_permission` (JSON `{ts, id, tool, what, detail, from_bg}`: the permission question that is waiting for an answer right now. It exists only while a prompt waits, and it is removed when the prompt is answered, times out, or is talked or typed over, and when backtalk exits cleanly. A leftover from a crash is cleared at the next start, before the heartbeat begins and before anything can ask a new question, so a screen never mistakes it for a live one. `id` is the prompt id a screen sends back with an Allow or Deny). All in `signals_dir`. The phone line adds five more, described under "The phone line": `.voice_call`, `.voice_guest_request`, `.voice_guest_feed`, `.voice_kid_mode` and `.voice_voiceprint`.

- **[ai-visualizer](https://github.com/jaredrhod/ai-visualizer)** is the matching face: four full-screen visualizers, including the living circuit board from my videos. Point its `bus_dir` at this folder (or set `signals_dir` here to its folder) and it performs your actual conversation, idling, listening, thinking, and speaking along with the voice.
- **[barehands](https://github.com/jaredrhod/barehands)**: point `barehands_state_dir` at its `state/` folder and the on-screen ring becomes your agent's face, breathing while idle, spinning while thinking, and pulsing with the voice while it talks.

Mind ([ai-memory-vault](https://github.com/jaredrhod/ai-memory-vault)), mouth (this), face (ai-visualizer), hands (barehands).

### The inbox — type at your agent from another program

Set `inbox_port` in `backtalk.json` (e.g. `8795`) and the running voice
session listens on `127.0.0.1:<port>`. Anything local can hand it a
message, which is queued the same way a typed terminal line is. It is
off by default, and it never binds anything but loopback.

Send one JSON object per line:

    {"text": "what's the status of the build?"}

and read back `{"ok": true}`. Multi-line `text` arrives as one message,
so a pasted block is one turn rather than twenty.

**`{"ok": true}` means queued, not "spoken as a turn."** The loop
decides what a queued line actually does with it, and that depends on
what backtalk is doing when it arrives: it can become a conversational
turn with a spoken reply, but it can just as easily end a pending
spoken permission check (typing over the question denies it, and the
line then goes on as a turn), be consumed as a voice-console verb
("clear the session", "usage report", ...), as a hangup phrase, or be
dropped unread if it lands while backtalk is shutting down. Don't build
retry or echo logic on the assumption that `ok: true` guarantees a
conversational reply is coming — it only guarantees the line was
accepted and handed off.

**Security: what you send here can control backtalk, not just talk to
it.** The inbox feeds the same queue as the microphone and the
terminal, so anything with local access to the port can drive the voice
console. Inbox text can no longer approve a waiting permission prompt
(typing `yes` here counts as talking over the question, so it is
denied), but an `allow` control line can, and any program on this
machine that can reach the port and read `.voice_permission` can send
one. Inbox text can also still turn the checks off: sending the console
phrase `stop asking for permission` followed by `confirm` flips
`permission_mode` to `bypassPermissions` (auto-approve), and that
change is written to `backtalk.json` and **survives a restart**. So the
port carries the same trust as your keyboard. Only run software you
trust on a machine where you'd trust it with your keyboard, and only
enable `inbox_port` for programs you control.

**Control lines: answer a prompt or stop one agent.** Besides text, a
line can carry a control. These are the three, exactly:

    {"control": {"action": "allow", "prompt_id": "<id>"}}
    {"control": {"action": "deny", "prompt_id": "<id>"}}
    {"control": {"action": "stop", "task_id": "<id>"}}

The prompt id comes from `.voice_permission` (see "Give it a face"), and
the task id is the background agent's id. The reply is the same shape as
for text: `{"ok": true}`, or `{"ok": false, "error": "<text>"}`. The
meaning differs, though: **`ok` on a control means it was applied, while
`ok` on text still only means queued.**

- A line carries text or a control, never both, and a line with both is
  refused. Text is never read as a control, whatever it says.
- Stop ends one background agent, picked by its id. It never interrupts
  the others, or the conversation.
- Inbox text never answers a waiting permission prompt. If you type
  while a prompt waits, that counts as talking over it: the prompt is
  denied and your text goes on as a normal message. Answer a prompt with
  an allow or deny control line, or by voice.
- A prompt id only works while its prompt is still waiting. A second
  answer for the same id is refused, and so is a wrong one.
- A control that replies `"timed out applying the control"` may still
  have been applied. Read `.voice_permission` again (or the list of
  running agents, for a stop) to see what actually happened.
- Text containing a NUL character is refused.

**Idle connections are closed after 60 seconds with no error frame** —
just an EOF. A GUI that wants to hold a persistent socket open needs to
detect the close and reconnect; there is no keepalive and no warning
before the cut.

## The phone line (optional)

Set `phone_line_port` in `backtalk.json` (default `0`, which is off; e.g. `8797`) and the running voice session listens on `127.0.0.1:<port>`. A program you run on the same machine (a phone-call relay) connects there and carries one phone call into the SAME live session the microphone talks to: its audio is heard, transcribed and checked locally, and the reply is spoken back down the same socket. It never binds anything but loopback, closes any non-127 peer unread, and **takes one call at a time** (a new valid call replaces the live one). If the port is taken, the log says so and the voice line carries on with the phone off.

**The wire format.** Every message is a type byte, a 4-byte big-endian length (1 to 65536), then the payload. Type `0x01` is a UTF-8 JSON object (at most 4096 bytes); type `0x02` is a 4-byte big-endian sequence number followed by mono 16-bit little-endian PCM at 16000 Hz, both directions (2 to 19200 bytes of PCM per frame, an even count). Uplink audio may arrive in any frame size (the relay sends 30 ms, 480 samples); downlink audio goes out in 20 ms frames (320 samples), paced in real time. The sequence number counts from 0 per direction per call and wraps at 2^32; gaps on the uplink are logged as a count and never fatal. A frame that breaks any of this (unknown type, bad length, odd or out-of-range PCM, JSON over 4096 bytes) ends the call with `refused` and closes the socket.

**The JSON control messages, every one, with their exact keys.** A JSON message must match one of these exactly; no extra keys.

From the relay to backtalk:

- `{"call": "start", "device": "<name>"}`: must be the first message on a connection, within 10 seconds of connecting. `device` is a non-empty printable string of at most 128 characters (the name the relay authenticated). Anything else first, or nothing within 10 seconds, gets `{"call": "ended", "reason": "refused"}` and the socket closes. A valid start ends any live call on another connection with `replaced` (the newer call wins). At most 4 connections may be waiting to start at once.
- `{"call": "end"}`: hang-up. backtalk answers `{"call": "ended", "reason": "hangup"}` and closes.
- `{"enroll": "car"}`: open the car enrollment stage on the live call (5 minutes; see "Enrolling your voice"). It is refused, with a log line and nothing on the wire, when voice ID is off, when there is no desk voiceprint yet, or when a window is already open. The window's state is published in `.voice_voiceprint`, and what it says goes down the call as speech.
- Anything else after the start (a second `start`, an unknown key, a non-object) is refused with a log line, and the call carries on.

From backtalk to the relay:

- `{"call": "started"}`: once, right after a valid start.
- `{"call": "ended", "reason": R}`: the call is over and the socket closes after it. R is `hangup` (the relay sent `{"call": "end"}`), `quit` (the owner, verified, said the quit phrase), `replaced` (a newer connection started a call), `shutdown` (the voice line is closing), or `refused` (a bad first message, no start within 10 seconds, or a bad frame). When the socket itself is lost nothing is sent.
- `{"state": S}`: S is `idle`, `listening`, `thinking` or `speaking`, the voice line's state, sent only while the reply in play belongs to the call (the call's own turns). A turn at the desk keyboard during a call is not forwarded; when one takes the speaker back to the PC the phone gets `{"state": "idle"}`.
- `{"flush": true}`: drop every downlink audio frame still queued, now. Sent whenever playback on the call stops in the middle of a reply: a barge-in, a mute, a reply that was cut, the speaker moving off the phone, or a playback error.
- `{"guest_request": true}`: a guest request card is waiting for the owner's tap. Content-free on purpose; the card itself is in `.voice_guest_request`.

Kid mode, guest card answers and the desk enrollment window are never on this socket: they are inbox controls (below). The comments at the top of `backtalk/phoneline.py` carry this same list; a relay should implement it from that text.

**No audio of anyone is ever written to disk.** Not Joe's, not a guest's, not for debugging. Call audio lives in memory, becomes a transcript and an embedding, and is dropped.

### Voice ID: who is speaking

Every utterance on a call is scored against the owner's voiceprint before its words are used. The model is **WeSpeaker ResNet34** (VoxCeleb, the project's own ONNX export, Apache-2.0 licence), run on the CPU by `onnxruntime`. It is never committed and never downloaded for you: put `voxceleb_resnet34.onnx` in `%LOCALAPPDATA%\backtalk\models\wespeaker\` (`~/.local/share/backtalk/models/wespeaker/` elsewhere). The file is **sha256-pinned**: its hash is checked before it is loaded, and a missing or different file means there is no embedder, so every verdict comes back unsure. The pinned hash and source are at the top of `backtalk/voiceid.py`.

Three verdicts, by cosine score against your voiceprint:

- **match**: the score is at or above `voiceid_accept` (default `0.70`). It is you.
- **no_match**: the score is below `voiceid_reject` (default `0.40`).
- **unsure**: anything in between, or no voiceprint yet, or the model is missing, or the utterance is shorter than `voiceid_min_speech_s` (default `1.0` seconds of speech). **Unsure counts as NOT you** (fail closed).

The starting values are deliberately strict and were set without a measurement of your voice or your car; `0.70` is a high bar, not a tuned one. Every score is logged as a number (`[voiceid] score=0.812 verdict=match`, never any audio), so you tune the two keys from the log after a real call. Voice ID is not anti-spoofing: a recording of your voice played back would pass.

### Enrolling your voice

Enrollment keeps numbers, never audio. It has two stages:

1. **Desk.** Opened only from the desktop app's Settings (the `enroll_open` control, a 5-minute window); a phone can't start it. Over the call you say at least six full sentences (each 2 seconds or longer, 30 seconds in all). The embeddings are averaged into your voiceprint, which replaces any older one. A sample that doesn't sound like the rest is dropped and the window keeps collecting.
2. **Car.** Started from the phone (`{"enroll": "car"}`), and only once a desk voiceprint exists. It adds an utterance only when that utterance already matches your desk voiceprint, so it can refine your print over the car's microphone but can never enroll a new voice.

The voiceprint is **numbers only**, at `%LOCALAPPDATA%\backtalk\voiceprint.json` (`~/.local/share/backtalk/voiceprint.json` elsewhere; the `voiceprint_path` key overrides it), outside every git repo. It is biometric data: keep it out of backups you share.

### Kid mode: a tap, never a voice

Voice ID is always on. What happens to a voice that isn't yours depends on **kid mode**, switched only by a tap in the desktop app or the phone's call screen, never by anything spoken or typed, so nobody can say it off.

- **Off (the default at the start of every call).** Any other voice, and anything unsure, is ignored completely. It is logged with an anonymous label and gets no reply, no mute and no brain. That includes you when voice ID can't be sure: it needs about a second of speech, so a lone short "stop" of yours that comes back unsure is ignored too. Say a little more ("stop talking, please"), or use the talk key or the app.
- **On.** A voice that isn't verified gets a locked-down guest chat: a separate session with no tools, no files, no CLAUDE.md, no memory and no vault, curse-free and kid-friendly. Any voice may mute playback ("stop"); console phrases, quit phrases and spoken "yes" from any other voice are dropped. If the guest asks for something to be done, the guest says it will pass it to the boss and a **guest request card** appears. Nothing runs until you tap Approve; then the exact words on the card go into the live session as a turn marked as relayed from a guest. Reject clears the card and nothing runs. Either answer is also spoken on the call, if one is live. A stale id, and a second answer for the same card, are refused.

Other voices on a call are told apart in memory only and labelled in order of first speech, "Voice 1", "Voice 2", and so on, in the guest feed and the log. No profile, no name, no age guess; the labels are dropped at hang-up and restart at Voice 1 on the next call. Your voiceprint is the only one ever stored.

Saying your quit phrase ("goodbye <name>") on a call, verified as you, **ends only the call**. The voice line keeps running.

### The phone line's files and controls

The state files, all in `signals_dir`:

- `.voice_call`: JSON `{ts, device, started}` while a call is live; gone when it ends.
- `.voice_guest_request`: JSON `{ts, id, transcript}` while a guest's request waits for your tap (one at a time; the id is `g-` and 12 hex characters).
- `.voice_guest_feed`: JSON lines `{"ts": float, "who": "guest" | "jarvis", "text": str}`, plus `"voice": "Voice N"` on a guest's own line (the anonymous label; absent on the assistant's lines). The call's guest conversation: emptied at boot and at each call start, newest 200 lines kept, visible after the call ends until the next one starts, and removed when the voice line closes.
- `.voice_kid_mode`: JSON `{"on": bool, "ts": float}`, written atomically when kid mode is tapped on or off during a call. No file means off (every call starts with it off); removed at hang-up, at boot and when the voice line closes.
- `.voice_voiceprint`: JSON `{ts, enrolled, model, desk_samples, car_samples, window}`, the voiceprint's status. Never the vector.

The new inbox controls, sent exactly like `allow` and `deny` (the reply is `{"ok": true}` when applied):

    {"control": {"action": "approve_guest", "request_id": "<id>"}}
    {"control": {"action": "reject_guest", "request_id": "<id>"}}
    {"control": {"action": "kid_mode", "on": true}}
    {"control": {"action": "enroll_open", "window_id": "<id>"}}

`kid_mode` takes a real JSON `true` or `false` (anything else is refused) and answers `"no call is live"` when there is no call. `enroll_open` is refused while a window is already open. The first `enroll_open` after a start can take longer than the inbox's 4-second control timeout while the voice model loads: the reply is then `"timed out applying the control"`, yet the window still opens. Read `.voice_voiceprint` (its `window`) to see what happened. Like every control, these carry the trust of your keyboard: only run software you trust on a machine with the inbox on.

## The fine print that matters

- **Usage:** every spoken turn is a real Claude Code turn, so a long voice session uses your plan the same way a long typing session does. The config pins the fast model tier on purpose; it's most of the speed, and it's the lighter draw.
- **Permissions: ask first, auto-approve by choice.** The default is `"ask"`: gated actions get a spoken permission check, answered by voice, by typing in backtalk's own terminal, or by an Allow/Deny control line (see "The inbox" above), and silence for about 75 seconds means no. `"bypassPermissions"` is auto-approve: the agent acts without asking, exactly like a terminal session with approvals off. Never hand-edit the file to switch; tell your agent to change it (takes effect the next time the voice line starts), or say "stop asking for permission" / "start asking again" in a voice session for a flip that happens immediately and saves itself.
- **Two microphone modes, and the words mean what you think.** Push to talk (the default): the mic is closed except while you hold the key, so nothing records in the background, ever. **Hands-free listening**: always listening with voice detection; the setup asks which you want, "go hands free" / "push to talk mode" switches live and saves itself, and the talk key still works in hands-free as your interrupt. Tradeoffs in `TROUBLESHOOTING.md`. (Hands-free is about the MICROPHONE. Approvals are a separate setting called auto-approve; the two never share a name.)
- **The talk key needs a global key listener.** For the key to work when the voice line isn't your focused window, the process has to watch keyboard events system-wide. `backtalk/ptt.py` compares each event against the one key you configured and discards the rest. It stores nothing and writes nothing anywhere. Ninety-one lines, so you can read all of it in a minute. macOS asks for Input Monitoring permission before it will run, which is the OS telling you what the program can see.
- **Pin the microphone if you wear a headset.** By default it records from the system default input, which the OS hands to a headset the moment one connects, taking your voice down the narrowband call profile and degrading what you hear at the same time. Set `"mic_device"` in backtalk.json to the input you want, by name (`"MacBook Pro Microphone"`), and the mic stays put whatever connects for output. A name that matches nothing falls back to the default with a log line rather than going mute. (Credit where due: this grew out of a proposal by MacphersonDesigns.)
- Something misbehaving? `TROUBLESHOOTING.md` covers the classics, and `logs/backtalk.log` has the receipts.

## Credits

Speech recognition by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT) running [OpenAI Whisper](https://github.com/openai/whisper) models (MIT). Voice by [Kokoro](https://github.com/hexgrad/kokoro) (Apache 2.0) with [espeak-ng](https://github.com/espeak-ng/espeak-ng) (GPL-3.0, used as a system tool) for phonemization. Voice ID by [WeSpeaker](https://github.com/wenet-e2e/wespeaker) ResNet34 (Apache 2.0), run with [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT). Built on the [Claude Agent SDK](https://docs.claude.com/en/api/agent-sdk/overview).

## Updating

backtalk improves continuously (several of its best fixes came from this community within hours of being reported). To update on macOS, double-click the `Update` icon setup left on your Desktop, or run `./update.sh` in this folder. On Windows, or any time, say **"pull the latest backtalk and tell me what changed"** to your agent — it does the same job. Your config, your keys, and your agent's identity live outside the tracked files, so updates never touch them. Installed through fullstack-agent? `./fullstack-agent/update.sh` (macOS) updates every piece at once and prints what changed.

## The rest of it

A voice is better with a face and a memory. The visualizer performs the conversation on screen while you talk, and the memory vault is what your agent actually speaks from, so it remembers you between sessions.

- **The whole stack, one command.** [fullstack-agent](https://github.com/jaredrhod/fullstack-agent) installs the memory, the voice, the face, and the hands, and wires them together for you. Pick only the pieces you want: https://jaredrhod.com
- **The videos.** Free series on all of it: https://youtube.com/@jaredrhod
- **The Discord.** Thousands of builders, and the fastest place to get unstuck: https://discord.gg/YSdsqMv3V8
- **Everything else,** free and open: https://jaredrhod.com

## Support

Free to use, and always will be. If this helped you out, you can buy me a coffee:

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/jaredrhod)

## License

Copyright (c) 2026 Jared Rhodenizer.

Licensed under the GNU Affero General Public License, version 3 or later (AGPL-3.0-or-later). **Use it in your business, commercially, for free.** Run it, change it, build your workflow on top of it, and charge for the work you do with it. The one rule is that it stays open: if you hand it to someone else, or run a modified version as a service other people use, your version ships under this same license with its source available. Credit me when you build on it. Want it inside a closed-source commercial product? Email license@jaredrhod.com. Full terms are in the LICENSE file and at https://www.gnu.org/licenses/agpl-3.0.html
