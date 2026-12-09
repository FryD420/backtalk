# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One live phone call: where each of its utterances goes.

Every call utterance is verified first. verify(u) is injected and
returns (verdict, embedding): in the live wiring it is
Verifier.assess(u.pcm, u.speech_s) (PhoneCalls._verify); a bare
verdict is accepted too (tests). The live wiring verifies on the
executor, inside the listen, and hands the result in as `checked`, so
amain never waits on a model (a first load takes seconds); without
`checked` the verify runs in a worker thread. Then it is routed by
callroute.route
with the call's kid mode, and ONLY a "match" verdict can ever reach
handle() (checked again here, fail closed):

  joe       verified Joe: handle(text, spoke_from=opened_at,
            source="call"), exactly the PTT path
  end_call  verified quit: ALSO through handle(source="call"), so a
            pending permission prompt keeps its priority; handle calls
            its end_call hook, which the wiring points at end_soon()
  ignore    kid mode OFF (the default): any voice but Joe's verified
            one. Logged with its anonymous label ("Voice N"), nothing
            else: no reply, no mute, no guest brain
  mute      any voice may mute: floor.silence("superseded"), and a
            guest reply in flight is cancelled. Never Turns.stop, never
            a permission answer
  drop      unverified words the console, a prompt or a quit would act
            on: logged, nothing else
  guest     unverified words: playback is silenced, the words go to the
            guest feed, and the GUEST brain answers through the same
            speak_reply as Joe's turns. Each sentence it speaks goes to
            the feed as "jarvis". A reply carrying <<pass_to_boss>>
            raises one guest request card (requests.new) and tells the
            phone {"guest_request": true}. Only Joe's tap runs anything.

Anonymous labels (Task 3.2b): verify may return (verdict, embedding);
the embedding the verifier already computed feeds CallVoices.label(),
only for voices that are not Joe's (the ignore log, the guest log line
"[guest] Voice N: ..." and the guest feed). Memory only; end() clears it.

Kid mode (Task 2.5) starts OFF on every call (a new Call per call),
is switched only by set_kid_mode() from the kid_mode inbox control (a
tap, never a voice), stays as set for the whole call (no timeout) and
is published in .voice_kid_mode. Switching it off mid guest reply cuts
that reply. The mute/drop/guest rows run only while it is ON.

The guest's reply runs as a task (like Turns.ask), so the call loop is
never held up while the guest thinks. A new guest utterance replaces a
reply still in flight. After every await, the call checks it is still
live (and still the newest guest utterance) before it acts, so nothing
starts after a hang-up. end(reason) cuts whatever is playing (reason
"call_dropped"), stops the guest brain (its session is thrown away) and
clears .voice_call and .voice_kid_mode. The guest feed is left alone: it stays visible until
the next call start resets it.
"""
import asyncio
import secrets
import threading
import time

from backtalk import callroute, main, signals
from backtalk.ears import Ears, transcribe  # noqa: F401  (tests swap them)
from backtalk.floor import _DIRECTION_TAG, Chunker
from backtalk.phoneline import PhoneLine, PhoneSource
from backtalk.voiceid import CallVoices
from backtalk.vlog import log

PASS_TAG = "pass_to_boss"


class _Tap:
    """Wraps the guest brain for speak_reply: passes every sentence
    through with its <<...>> tags lifted out (a guest's stage directions
    never reach the mouth, so never .voice_direction: the face belongs
    to Joe's agent, not to the guest), and on the way writes what will
    be SPOKEN (the same Chunker clean the floor uses: no tags, no code)
    to the guest feed, and notes whether the reply carried
    <<pass_to_boss>>."""

    def __init__(self, brain, floor):
        self.brain = brain
        self.passed = False
        self.token = None             # the reply's floor token, once begun
        self._floor = floor
        self._chunker = Chunker(lambda *_: None)

    async def ask_stream(self, text):
        # speak_reply calls floor.fg_begin() before it iterates, so this
        # is the reply's token. Once the floor is silenced (a mute, a
        # takeover) the rest is never spoken, so it is never fed either.
        token = self.token = self._floor.fg_token
        async for raw in self.brain.ask_stream(text):
            said, dirs = self._chunker.clean(raw)
            if any(d.strip().lower() == PASS_TAG for d in dirs):
                self.passed = True
            if said and self._floor.fg_token == token:
                signals.guest_feed("jarvis", said)
            yield _DIRECTION_TAG.sub(" ", raw)


class Call:
    def __init__(self, device: str, mouth, floor, turns, handle,
                 guest_factory, verify, requests, send=None, claim=None,
                 on_air=None, on_end=None, wait_air=None):
        self.device = device
        self.mouth = mouth
        self.floor = floor
        self.turns = turns            # held, never stopped from here
        self.handle = handle
        self.guest_factory = guest_factory
        self.verify = verify
        self.requests = requests
        self._send = send             # callable(dict) to the phone, or None
        # claim(): put the mouth on this call's sink before a reply to an
        # utterance of the call (Joe's turn or the guest's answer)
        self._claim = claim or (lambda: None)
        # on_air(): is the mouth on this call's sink? end() cuts playback
        # only then (a desk reply playing on the PC is not the call's)
        self._on_air = on_air or (lambda: True)
        # on_end(call): told once end() has finished (the wiring then
        # restores the PC sink and, for a quit, closes the line)
        self._on_end = on_end
        # wait_air(): async; returns once the call may have the speaker
        # WITHOUT taking it from anyone (a desk reply on the PC finishes
        # first) and the mouth is on this call's sink. Only Joe's verified
        # turn may take the floor from the PC; a guest reply waits here.
        self._wait_air = wait_air
        # the per-call anonymous labels ("Voice N"): in memory, one set
        # per call, asked only about voices that are not Joe's, wiped
        # in end()
        self.voices = CallVoices()
        self.kid_mode = False         # every call starts with it off
        self._tap = None              # the guest reply's _Tap, if any
        self.live = True
        self.ended_reason = None
        self.reply_task: asyncio.Task | None = None
        self.end_task: asyncio.Task | None = None
        self._guest = None
        self._gen = 0                 # bumps per guest utterance

    # ---- one utterance ---------------------------------------------------

    async def on_utterance(self, u, text: str, checked=None) -> None:
        """checked: the verify result already computed off the loop (the
        live wiring), or None to verify here in a worker thread."""
        if not self.live:
            log("[call] utterance after the call ended: ignored")
            return
        if not (text or "").strip():
            return
        try:
            # the real verifier scores an embedding: keep it off the loop
            got = (checked if checked is not None
                   else await asyncio.to_thread(self.verify, u))
            # the verifier hands back (verdict, embedding): the embedding
            # it already computed feeds the label, nothing is embedded
            # twice. A bare verdict (no embedding) is fine too.
            verdict, vec = got if isinstance(got, tuple) else (got, None)
        except Exception as e:
            log(f"[call] voice check failed ({e!r}"[:120]
                + "): treated as unverified")
            verdict, vec = "unsure", None
        if not self.live:
            return
        where = callroute.route(text, verdict, self.kid_mode,
                                main.QUIT_PHRASES)
        if where in ("joe", "end_call"):
            if verdict != "match":
                # route() never does this; if it ever did, fail closed:
                # source="call" trusts the caller to have verified
                log(f"[call] route {where!r} without a match: dropped")
                return
            self._claim()
            await self.handle(text, spoke_from=u.opened_at, source="call")
        elif where == "ignore":
            # kid mode off: nothing at all, not even a mute
            log(f"[call] ignored ({self.voices.label(vec)}): {text}")
        elif where == "mute":
            # playback stops, and a guest reply stops generating; Joe's
            # turn (Turns) and any permission prompt are never touched.
            # Only the CALL's playback: a desk reply on the PC is not
            # the caller's to mute.
            if self._on_air():
                self.floor.silence("superseded")
            self._gen += 1            # a guest reply still being set up
            await self._cancel_reply()  # never starts either
        elif where == "drop":
            log(f"[call] dropped (unverified): {text}")
        else:
            await self._to_guest(text, self.voices.label(vec))

    # ---- kid mode (a tap) ------------------------------------------------

    async def set_kid_mode(self, on: bool) -> None:
        """The kid_mode control's one way in. Off cuts the guest: its
        generation if still running, and its playback even after the
        generation finished (speak_reply returns at fg_done while the
        queued chunks still play under the same token). The floor is
        silenced only while it still holds the guest reply's token: any
        reply of Joe's calls fg_begin, which bumps the token, so Joe's
        reply and turn are never touched."""
        if not self.live:
            return
        self.kid_mode = on is True
        signals.kid_mode_set(self.kid_mode)
        log(f"[call] kid mode {'on' if self.kid_mode else 'off'} (tap)")
        if not self.kid_mode:
            self._gen += 1            # a guest reply being set up never starts
            tap = self._tap
            if (tap is not None and tap.token is not None
                    and tap.token == self.floor.fg_token
                    and self.floor.active()):
                self.floor.silence("superseded")
            await self._cancel_reply()

    async def _to_guest(self, text, voice="Voice ?"):
        if self._on_air():
            # the call's own playback only; a desk reply on the PC is
            # left alone and the guest's answer waits for it (wait_air)
            self.floor.silence("superseded")
        log(f"[guest] {voice}: {text}")
        signals.guest_feed("guest", text, voice=voice)
        self._gen += 1
        gen = self._gen
        await self._cancel_reply()
        # the await above can let end() (or a newer guest utterance) in:
        # never start a reply for a call that is over, or a stale one
        if not self.live or gen != self._gen:
            return
        self.reply_task = asyncio.create_task(self._guest_reply(text))

    async def _cancel_reply(self):
        task, self.reply_task = self.reply_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _guest_reply(self, text):
        if not self.live:
            return                  # never a fresh guest brain after hang-up
        if self._wait_air is not None:
            await self._wait_air()  # a desk reply on the PC goes first
            if not self.live:
                return
        if self._guest is None:
            self._guest = self.guest_factory()
        tap = self._tap = _Tap(self._guest, self.floor)
        try:
            await main.speak_reply(tap, self.floor, text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log(f"[call] guest reply failed: {e!r}"[:200])
        finally:
            # a tag already STREAMED (seen in the brain's output, spoken
            # or not) is a card, even if the reply was then cut, by a
            # mute or by the kid-mode off tap. Harmless: approving the
            # card still needs Joe's own tap.
            if tap.passed:
                self._raise_card(text)

    def _raise_card(self, text):
        try:
            req_id = self.requests.new(text)
            log(f"[call] guest request {req_id} is waiting for Joe")
        except Exception as e:
            log(f"[call] could not publish the guest request: {e!r}"[:200])
            return
        if self.live and self._send is not None:
            try:
                self._send({"guest_request": True})
            except Exception as e:
                log(f"[call] could not tell the phone: {e!r}"[:200])

    # ---- the end ---------------------------------------------------------

    def end_soon(self, reason: str) -> None:
        """For handle()'s synchronous end_call hook (on the loop)."""
        if self.live and (self.end_task is None or self.end_task.done()):
            self.end_task = asyncio.get_running_loop().create_task(
                self.end(reason))

    async def end(self, reason: str) -> None:
        if not self.live:
            return
        self.live = False
        self.ended_reason = reason
        self.kid_mode = False         # it lives and dies with the call
        self.voices.clear()           # the guest labels die with it too
        if self.floor.active() and self._on_air():
            self.floor.silence("call_dropped")
        await self._cancel_reply()
        guest, self._guest = self._guest, None
        if guest is not None:
            try:
                await guest.stop()
            except Exception as e:
                log(f"[call] guest stop failed: {e!r}"[:200])
        signals.call_cleared()
        signals.kid_mode_cleared()
        log(f"[call] ended ({reason})")
        if self._on_end is not None:
            try:
                self._on_end(self)
            except Exception as e:
                log(f"[call] on_end failed: {e!r}"[:200])


# ---- the phone line wired into the voice line (Task 3.5) -----------------

_ENROLL = object()     # a listen result that an enrollment window took
PHONE_STATES = ("idle", "listening", "thinking", "speaking")
PENDING_MAX = 20       # caller lines that may wait for a desk reply


class PhoneCalls:
    """The phone line's calls inside amain: a second ear and a second
    mouth, every utterance verified.

    amain adds ONE waiter (waiter()) to its asyncio.wait set and ONE
    branch (on_done()). The waiter is the live call's listen on the
    executor, or, with no call live, a wake future that a call start
    resolves so the loop picks the call's listen up at once.

    THREADS. PhoneLine calls on_start/on_audio/on_control/on_close from
    its own threads, and on_close also runs INLINE inside
    close_current() on the loop. Only the cheap, thread-safe parts run
    there: the call's PhoneSource is made in on_start (so the first
    uplink frame already has a home) and closed in on_close; {"call":
    "started"} goes out from on_start, on the line thread, so it reaches
    exactly that connection. Everything else is posted to ONE queue and
    run in order by one task on the loop: a replaced call's end is
    awaited (Call.end, guest stopped, files cleared) before the new call
    is published in main.CURRENT_CALL. A close for a call already ended
    is ignored (a double end is normal: a quit closes the line, which
    reports the close back). Every event carries its connection's own
    token (PhoneLine passes it to on_start, on_control and on_close), so
    a late close or control from an old socket never touches a newer
    call, and a quit closes the line by its own call's token only.

    THE EARS. One Ears and one PhoneSource per call, the source closed
    at the end. The listen is gated while the mouth speaks unless
    phone_barge_in, and aborted through a generation counter (like
    _MIC["gen"]) that every call start and end bumps. Ears.endpoint()
    clears in_utterance on return, so this keeps its own `hearing`
    flag up from the end of the utterance until it has been transcribed
    (or offered to enrollment), exactly as listen_once keeps
    in_utterance through transcription: the floor (user_active) must not
    let news talk over a phone utterance still being turned into text.

    AN OPEN ENROLLMENT WINDOW takes the utterance first (Enrollment.offer
    embeds it, the pcm is dropped): it is never transcribed or routed,
    and the line it returns is spoken on the phone. The desk window is
    opened only by the enroll_open control (desktop Settings); a
    {"enroll": "car"} frame on a live call opens a car window, which
    only ever adds samples that already match. While EITHER window is
    open (up to 5 minutes) it takes EVERY call utterance, Joe's
    "goodbye jarvis" included, and a car utterance that does not verify
    is simply dropped (fail closed): hang up from the phone's own UI.

    WHICH SINK. A call start puts the mouth on the call's PhoneSink,
    unless a desk reply is thinking or playing on the PC right then:
    that reply stays on the PC (never cut, never sent down the phone),
    and the mouth moves to the phone only when something is meant for
    the caller (claim and wait_air, below). A PTT press or open-mic
    utterance at the desk during a call takes the PC sink (Joe,
    2026-12-09); typed and inbox lines leave the sink where it is. Only a VERIFIED Joe utterance on the phone may take the floor
    back from a desk reply (Joe talking over himself, as at the desk;
    what was cut goes to .voice_unspoken). Everything else meant for the
    caller, the guest's answer, an enrollment line, a CALL_SAY line,
    WAITS while a desk reply is thinking or playing on the PC (wait_air,
    a pending list for lines) and then plays on the phone: never cut,
    never lost (a line still waiting at hang-up goes to .voice_unspoken
    as call_dropped; past PENDING_MAX waiting lines the oldest goes
    there as superseded). A guest "stop" mutes only the call's own
    playback. The phone's ears are gated (no barge-in) only while the
    mouth speaks ON THE PHONE: a reply on the PC speakers is not the
    phone mic's echo, so the phone is still heard during a desk reply.
    But hearing on the phone pauses only the CALL's own playback
    (hearing_now, OR'd into Floor user_active, is False while the mouth
    is on the PC): a desk reply keeps playing while the phone catches
    and transcribes something, so road noise, kids, or the desk reply's
    own sound reaching the phone mic can never stall it. What the phone
    caught is still verified and routed; only verified Joe takes the
    floor from the desk (a guest answer to an echo just waits, and a
    newer guest utterance replaces it).
    The PC sink is the Mouth's own PcSink, kept and reused (audio law
    #1: one long-lived output stream), never a fresh one.

    SENDS are bound to the call (PhoneLine.bind_current inside on_start):
    a replaced call's state frames, guest-card ping and PhoneSink audio
    go nowhere instead of reaching the newer connection. {"state": S}
    is forwarded only while the mouth is on the call's sink (the call's
    own turns); a desk turn's states stay off the phone, and a desk turn
    taking the mouth back to the PC tells the phone "idle".

    THE VERIFY runs on the executor inside the listen, after the
    transcription, and its result rides the waiter into on_done: amain's
    branch never waits on the model (a first load takes seconds), so a
    desk key press is never held up. A verify that raises is "unsure"
    (fail closed).

    VOICE ID DOWN (the verifier failed to build at boot): verifier is
    None and every verdict is "unsure" (fail closed); enrollment is None.

    THE END (hang-up, quit, socket lost, replaced, shutdown): the listen
    is aborted and the source closed; if a reply of Joe's was going to
    the phone, Turns stops LISTENING to it with reason call_dropped (the
    CLI turn is never interrupted; what it still says is filed); then
    Call.end silences the floor (call_dropped) and only after that is
    the PC sink restored, so nothing of the cut reply plays on the PC.
    Background news is held (Floor news_hold) until all of that is done.
    A socket loss ("dropped") ends the call as call_dropped.
    """

    def __init__(self, port, *, mouth, floor, turns, make_handle,
                 verifier, enrollment, requests, guest_factory=None,
                 barge_in=False, ears_factory=None, transcribe_fn=None,
                 sink_factory=None, line_factory=PhoneLine):
        from backtalk.mouth import PhoneSink
        self.mouth = mouth
        self.floor = floor
        self.turns = turns
        self.make_handle = make_handle
        self.verifier = verifier
        self.enrollment = enrollment
        self.requests = requests
        self.barge_in = bool(barge_in)
        self._guest_factory = guest_factory
        self._ears_factory = ears_factory
        self._transcribe = transcribe_fn
        self._sink_factory = sink_factory or PhoneSink
        self.pc_sink = mouth.sink        # the Mouth's own PcSink
        self.call: Call | None = None
        self.ears = None
        self.source: PhoneSource | None = None
        self.phone_sink = None
        self.hearing = False
        self.loop = None
        self._gen = 0                    # aborts a listen from another call
        self._lock = threading.Lock()    # _src_live
        # (token, PhoneSource) of the connection the line calls current
        self._src_live: tuple | None = None
        self._call_seq = None            # the live call's line token
        self._fut = None                 # the listen in flight
        self._wake = None                # resolved when a call starts
        self._events: asyncio.Queue | None = None
        self._task = None
        self._unstate = None
        self._send_json = None           # the live call's bound senders
        self._send_audio = None
        self._pending: list = []         # caller lines waiting for the air
        self._flusher = None
        self.line = line_factory(port, self._on_start, self._on_audio,
                                 self._on_control, self._on_close, log=log)

    # ---- lifecycle ---------------------------------------------------

    def start(self, loop):
        """Listen (never raises). Returns the port, or None when off."""
        self.loop = loop
        self._events = asyncio.Queue()
        self._task = loop.create_task(self._run(), name="phone-calls")
        return self.line.start()

    async def shutdown(self):
        """The voice line is closing: end the call ("shutdown")."""
        call = self.call
        try:
            self.line.stop("shutdown")   # no new calls; the live one ends
        except Exception as e:
            log(f"[call] could not close the line: {e!r}"[:200])
        if call is not None:
            await self._finish(call, "shutdown")
        self._gen += 1
        if self._task is not None:
            self._task.cancel()

    @property
    def live(self) -> bool:
        """A call is in progress, or still being wound down: background
        news waits while this is True."""
        return self.call is not None

    def hearing_now(self) -> bool:
        """The phone is catching or transcribing an utterance AND the
        mouth is on the call's sink: only then does it hold the floor
        (Floor user_active). During a desk reply on the PC it is False,
        so the desk reply never stalls on what the phone hears."""
        if self.phone_sink is None or self.mouth.sink is not self.phone_sink:
            return False
        ears = self.ears
        return bool(self.hearing
                    or (ears is not None and ears.in_utterance))

    # ---- the line's callbacks (any thread) -----------------------------

    def _post(self, ev):
        try:
            self.loop.call_soon_threadsafe(self._events.put_nowait, ev)
        except Exception as e:           # the loop is gone: shutting down
            log(f"[call] line event lost ({ev[0]}): {e!r}"[:200])

    def _on_start(self, device, token):
        src = PhoneSource()
        # bound to THIS connection (we are inside PhoneLine's on_start)
        send_json, send_audio = self.line.bind_current()
        with self._lock:
            self._src_live = (token, src)
        send_json({"call": "started"})
        self._post(("start", token, device, src, send_json, send_audio))

    def _on_audio(self, seq, pcm):
        live = self._src_live
        if live is not None:
            live[1].push(pcm)

    def _on_control(self, msg, token):
        self._post(("control", token, msg))

    def _on_close(self, reason, token):
        src = None
        with self._lock:
            # only THIS connection's source: a newer call's is left alone
            if self._src_live is not None and self._src_live[0] == token:
                src, self._src_live = self._src_live[1], None
        if src is not None:
            src.close()              # the ears read silence, then abort
        self._post(("close", token, reason))

    # ---- the one task that runs the line's events, in order -----------

    async def _run(self):
        while True:
            ev = await self._events.get()
            try:
                kind = ev[0]
                if kind == "start":
                    await self._begin(*ev[1:])
                elif kind == "close":
                    _, seq, reason = ev
                    if self.call is not None and seq == self._call_seq:
                        await self._finish(
                            self.call,
                            "call_dropped" if reason == "dropped" else reason)
                    else:
                        log(f"[call] line closed ({reason}), no call to end")
                elif kind == "ended":
                    await self._finish(ev[1], ev[1].ended_reason)
                elif kind == "control":
                    await self._control(*ev[1:])
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log(f"[call] line event {ev[0]} failed: {e!r}"[:200])

    async def _begin(self, seq, device, src, send_json, send_audio):
        if self.call is not None:
            # the old call is fully over BEFORE the new one is published
            # (else its late kid_mode_cleared would wipe the new 'on')
            await self._finish(self.call, "replaced")
        call = Call(device, self.mouth, self.floor, self.turns, None,
                    self._guest_factory or _default_guest, self._verify,
                    self.requests, send=send_json,
                    claim=self._claim,
                    on_air=lambda: self.mouth.sink is self.phone_sink,
                    on_end=lambda c: self._post(("ended", c)),
                    wait_air=self._wait_air)
        # handle()'s end_call hook: a verified quit ends THIS call
        call.handle = self.make_handle(lambda: call.end_soon("quit"))
        self.call, self._call_seq, self.source = call, seq, src
        self._send_json, self._send_audio = send_json, send_audio
        self.ears = (self._ears_factory or Ears)()
        self.phone_sink = self._sink_factory(send_audio, send_json)
        if self._desk_busy():
            # a desk reply thinking or playing on the PC stays there:
            # claim/wait_air move the mouth before anything for the caller
            log("[call] a desk reply has the PC: the call waits for it")
        else:
            self._use_sink(self.phone_sink)
        signals.call_live(device, time.time())
        signals.guest_feed_reset()
        self._unstate = signals.on_state(self._forward_state)
        main.CURRENT_CALL["call"] = call
        main.CALL_SAY["fn"] = self.say_soon
        self._gen += 1
        self._wake_amain()
        log(f"[call] call live ({device})")

    async def _finish(self, call, reason):
        if self.call is not call:
            return                       # already ended: a double end
        self._gen += 1                   # the listen in flight aborts
        token = self._call_seq
        src, self.source = self.source, None
        with self._lock:
            if self._src_live is not None and self._src_live[1] is src:
                self._src_live = None
        if src is not None:
            src.close()
        if self._unstate is not None:
            self._unstate()
            self._unstate = None
        if (self.mouth.sink is self.phone_sink and self.turns is not None
                and self.turns.busy):
            # stop LISTENING to Joe's reply (never an interrupt): what the
            # turn still says goes to .voice_unspoken as call_dropped
            self.turns.speak_task.cancel("call_dropped")
        try:
            await call.end(reason)       # silences the floor first
        except Exception as e:
            log(f"[call] end failed: {e!r}"[:200])
        if self.mouth.sink is not self.pc_sink:
            self.mouth.set_sink(self.pc_sink)
        self.phone_sink = None
        self._send_json = self._send_audio = None
        if self._pending:
            lines, self._pending = self._pending, []
            log(f"[call] {len(lines)} line(s) for the caller never said: "
                f"the call ended")
            signals.unspoken("fg", "call_dropped", " ".join(lines))
        if main.CURRENT_CALL["call"] is call:
            main.CURRENT_CALL["call"] = None
        if main.CALL_SAY["fn"] == self.say_soon:
            main.CALL_SAY["fn"] = None
        self.call = None
        self.ears = None
        self.hearing = False
        self._call_seq = None
        if call.ended_reason == "quit":
            # tells the phone {"call": "ended", "reason": "quit"} on THIS
            # call's connection only (a newer one is never closed); the
            # close it reports back finds no call and is ignored
            self.line.close_current("quit", token)
        self._wake_amain()

    async def _control(self, seq, msg):
        if msg != {"enroll": "car"}:
            log(f"[call] control refused: {msg!r}"[:120])
            return
        if (self.call is None or seq != self._call_seq
                or self.enrollment is None):
            log("[call] enroll/car with no live call: refused")
            return
        ok, err = await asyncio.to_thread(
            self.enrollment.open, "car", "car-" + secrets.token_hex(6))
        log("[call] car enrollment window "
            + ("open" if ok else f"refused: {err}"))

    # ---- sinks and lines -----------------------------------------------

    def _use_sink(self, sink):
        if sink is None or self.mouth.sink is sink:
            return
        if self.floor.active():
            self.floor.silence("superseded")
        self.mouth.set_sink(sink)

    def _claim(self):
        """Verified Joe only: takes the floor, even from a desk reply."""
        if self.call is not None and self.call.live:
            self._use_sink(self.phone_sink)

    def _desk_busy(self) -> bool:
        """A desk reply is thinking or playing on the PC speakers."""
        if self.mouth.sink is not self.pc_sink:
            return False
        return bool(self.floor.active() or self.mouth.speaking
                    or (self.turns is not None and self.turns.busy))

    async def _wait_air(self):
        """For the caller's non-Joe lines: wait out a desk reply, never
        cut it, then put the mouth on the phone (nothing is playing by
        then, so nothing is taken from anyone)."""
        while (self.call is not None and self.call.live
               and self._desk_busy()):
            await asyncio.sleep(0.05)
        if self.call is not None and self.call.live:
            self._use_sink(self.phone_sink)

    def desk_turn(self, silence=False):
        """A PTT press or open-mic utterance at the desk during a call: its
        reply plays on the PC (Joe, 2026-12-09). The press has already
        taken the floor (turns.press); the open mic passes silence=True."""
        if self.call is None or self.mouth.sink is self.pc_sink:
            return
        if silence and self.floor.active():
            self.floor.silence("superseded")
        self.mouth.set_sink(self.pc_sink)
        # the call's own reply (if any) is over, and the desk turn's
        # states are not forwarded: tell the phone it is idle now
        send = self._send_json
        if send is not None:
            send({"state": "idle"})

    def _forward_state(self, name):
        """Only the call's own turns: while the mouth is on the call's
        sink. A desk turn on the PC stays off the phone."""
        send = self._send_json
        if (name in PHONE_STATES and send is not None
                and self.phone_sink is not None
                and self.mouth.sink is self.phone_sink):
            send({"state": name})

    def say_soon(self, text):
        """main.CALL_SAY: speak a line on the call. Never blocks, from any
        thread: it only schedules the line onto the loop."""
        try:
            self.loop.call_soon_threadsafe(self._say, text)
        except Exception as e:
            log(f"[call] could not queue a line: {e!r}"[:200])

    def _say(self, text):
        """A line for the caller (CALL_SAY, enrollment). Waits, in order,
        while a desk reply has the PC speakers; then plays on the phone."""
        if self.call is None or not self.call.live or not text:
            return
        self._pending.append(text)
        if len(self._pending) > PENDING_MAX:
            # a desk reply that runs and runs: keep the newest lines,
            # file the oldest, never grow without bound
            old = self._pending.pop(0)
            signals.unspoken("fg", "superseded", old)
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.get_running_loop().create_task(
                self._flush_pending())

    async def _flush_pending(self):
        await self._wait_air()
        lines, self._pending = self._pending, []
        if self.call is None or not self.call.live:
            return                   # _finish already logged them
        for t in lines:
            self.mouth.say(t)

    def _verify(self, u):
        """verify for Call: Verifier.assess, (verdict, embedding). No
        verifier (voice ID failed at boot): unsure, fail closed."""
        if self.verifier is None:
            return "unsure", None
        return self.verifier.assess(u.pcm, u.speech_s)

    # ---- the ear: one waiter, one branch in amain ----------------------

    def _wake_amain(self):
        w, self._wake = self._wake, None
        if w is not None and not w.done():
            w.set_result(None)

    def waiter(self):
        """The future amain waits on beside the key, typed and mic."""
        if self._fut is not None:
            return self._fut
        if (self.call is not None and self.call.live
                and self.source is not None and self.ears is not None):
            g, ears, src = self._gen, self.ears, self.source
            self._fut = self.loop.run_in_executor(
                None, lambda: self._listen(g, ears, src))
            return self._fut
        if self._wake is None or self._wake.done():
            self._wake = self.loop.create_future()
        return self._wake

    def _listen(self, g, ears, src):
        """Executor thread: one utterance, transcribed and verified (or
        enrolled). Returns (gen, utterance, text, checked)."""
        u = ears.endpoint(
            src, gate=lambda: ((not self.barge_in) and self.mouth.speaking
                               and self.mouth.sink is self.phone_sink),
            abort=lambda: self._gen != g)
        if u is None or self._gen != g:
            return g, None, None, None
        self.hearing = True
        try:
            enr = self.enrollment
            if enr is not None and not enr.closed:
                return g, _ENROLL, enr.offer(u.pcm, u.speech_s), None
            fn = self._transcribe or transcribe
            text = fn(u.pcm)
            if not (text or "").strip() or self._gen != g:
                return g, u, text, None
            # verified here, on the executor: a first model load never
            # holds up amain (a desk key press waits on none of it)
            try:
                checked = self._verify(u)
            except Exception as e:
                log(f"[call] voice check failed ({e!r}"[:120]
                    + "): treated as unverified")
                checked = None
            if checked is None:
                checked = ("unsure", None)       # fail closed
            return g, u, text, checked
        finally:
            self.hearing = False

    async def on_done(self, fut):
        """amain's branch for the phone waiter. Never raises."""
        if fut is self._wake:
            self._wake = None
            return
        if fut is not self._fut:
            return
        self._fut = None
        try:
            g, u, text, checked = fut.result()
        except Exception as e:
            log(f"[call] phone ears failed: {e!r}"[:200])
            await asyncio.sleep(0.2)     # never a hot loop
            return
        call = self.call
        if g != self._gen or call is None or not call.live or u is None:
            return
        if u is _ENROLL:
            if text:
                self._say(text)
            return
        try:
            await call.on_utterance(u, text, checked=checked)
        except Exception as e:
            log(f"[call] utterance failed: {e!r}"[:200])


def _default_guest():
    from backtalk import guest
    return guest.GuestBrain()
