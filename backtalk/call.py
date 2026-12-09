# backtalk: talk to your Claude Code agent out loud.
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One live phone call: where each of its utterances goes.

Every call utterance is verified first (verify(u) -> Verdict, injected:
a stub "unsure" until voice ID lands, then the real verifier), then
routed by callroute.route:

  joe       verified Joe: handle(text, spoke_from=opened_at,
            source="call"), exactly the PTT path
  end_call  verified quit: ALSO through handle(source="call"), so a
            pending permission prompt keeps its priority; handle calls
            its end_call hook, which the wiring points at end_soon()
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

The guest's reply runs as a task (like Turns.ask), so the call loop is
never held up while the guest thinks. A new guest utterance replaces a
reply still in flight. After every await, the call checks it is still
live (and still the newest guest utterance) before it acts, so nothing
starts after a hang-up. end(reason) cuts whatever is playing (reason
"call_dropped"), stops the guest brain (its session is thrown away) and
clears .voice_call. The guest feed is left alone: it stays visible until
the next call start resets it.
"""
import asyncio

from backtalk import callroute, main, signals
from backtalk.floor import Chunker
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
        self._floor = floor
        self._chunker = Chunker(lambda *_: None)

    async def ask_stream(self, text):
        # speak_reply calls floor.fg_begin() before it iterates, so this
        # is the reply's token. Once the floor is silenced (a mute, a
        # takeover) the rest is never spoken, so it is never fed either.
        token = self._floor.fg_token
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
            verdict = await asyncio.to_thread(self.verify, u)
        except Exception as e:
            log(f"[call] voice check failed ({e!r}"[:120]
                + "): treated as unverified")
            verdict = "unsure"
        if not self.live:
            return
        where = callroute.route(text, verdict, main.QUIT_PHRASES)
        if where in ("joe", "end_call"):
            await self.handle(text, spoke_from=u.opened_at, source="call")
        elif where == "mute":
            # playback stops, and a guest reply stops generating; Joe's
            # turn (Turns) and any permission prompt are never touched
            self.floor.silence("superseded")
            self._gen += 1            # a guest reply still being set up
            await self._cancel_reply()  # never starts either
        elif where == "drop":
            log(f"[call] dropped (unverified): {text}")
        else:
            await self._to_guest(text)

    async def _to_guest(self, text):
        self.floor.silence("superseded")
        signals.guest_feed("guest", text)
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
        tap = _Tap(self._guest, self.floor)
        try:
            await main.speak_reply(tap, self.floor, text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log(f"[call] guest reply failed: {e!r}"[:200])
        finally:
            # a tag already STREAMED (seen in the brain's output, spoken
            # or not) is a card, even if the reply was then cut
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
        log(f"[call] ended ({reason})")
