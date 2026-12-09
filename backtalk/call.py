# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One live phone call: where each of its utterances goes.

Every call utterance is verified first (verify(u) -> Verdict, injected:
a stub "unsure" until voice ID lands, then the real verifier), then
routed by callroute.route with the call's kid mode:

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

from backtalk import callroute, main, signals
from backtalk.floor import Chunker
from backtalk.voiceid import CallVoices
from backtalk.vlog import log

PASS_TAG = "pass_to_boss"


class _Tap:
    """Wraps the guest brain for speak_reply: passes every sentence
    through untouched, and on the way writes what will be SPOKEN (the
    same Chunker clean the floor uses: no tags, no code) to the guest
    feed, and notes whether the reply carried <<pass_to_boss>>."""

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
            yield raw


class Call:
    def __init__(self, device: str, mouth, floor, turns, handle,
                 guest_factory, verify, requests, send=None):
        self.device = device
        self.mouth = mouth
        self.floor = floor
        self.turns = turns            # held, never stopped from here
        self.handle = handle
        self.guest_factory = guest_factory
        self.verify = verify
        self.requests = requests
        self._send = send             # callable(dict) to the phone, or None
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

    async def on_utterance(self, u, text: str) -> None:
        if not self.live:
            log("[call] utterance after the call ended: ignored")
            return
        if not (text or "").strip():
            return
        try:
            # the real verifier scores an embedding: keep it off the loop
            got = await asyncio.to_thread(self.verify, u)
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
            await self.handle(text, spoke_from=u.opened_at, source="call")
        elif where == "ignore":
            # kid mode off: nothing at all, not even a mute
            log(f"[call] ignored ({self.voices.label(vec)}): {text}")
        elif where == "mute":
            # playback stops, and a guest reply stops generating; Joe's
            # turn (Turns) and any permission prompt are never touched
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
        if self.floor.active():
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
