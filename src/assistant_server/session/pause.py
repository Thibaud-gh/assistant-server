"""`ReplyPause`: a reply held while a judge decides whether the speech over it was for the assistant.

Speech over a reply either cuts it or, when the device can pause its speaker (`ready`), holds
it: no more frames are sent (playback.Playback asks `held` under the engine's lock), the device
keeps what it has, and the speech becomes a request of its own that commits nothing before the
verdict (judges.barge.Barge). "ignore" drops that request and the reply goes on; anything else
stops the reply for good. A wake word, a cancel or the end of the reply ends the pause first
(`end`), and whichever comes first is the only one acted on (`settled` is called once).

Locks: `barge` and `warm` are written under the engine's lock. A verdict comes from the
judge's own thread and is acted on under the engine's packet_lock, so never in the middle of a
signal of the device; by then something the device said may already have ended the reply or
the request over it, and nothing resumes.
"""

import time

from ..judges.barge import Barge, mark


class ReplyPause:
    """The pause of one session's replies (`engine`: its TurnEngine)."""

    def __init__(self, engine):
        self.engine = engine
        # The barge-in in progress, and (turn, judge process) started with a reply for one.
        self.barge = None
        self.warm = None

    def ready(self):
        """Whether speech over a reply can pause it instead of cutting it: the device can pause
        its speaker, it is listened to over its replies (echo cancellation), and the assistant
        has it on."""
        engine = self.engine
        return bool(
            engine.can_pause_playback
            and engine.echo_cancellation
            and engine.capture_continuity
            and getattr(engine.assistant, "barge_pause", True)
            and engine.capture_source != "replay"
        )

    def begin(self, owner, data):
        """Speech over the reply of turn `owner` (`data`: the resume decision): hold it and let a
        judge decide whether the speech was meant for the assistant. False when this reply cannot
        be paused (no capability, a request that would continue in the next turn, the reply already
        sent whole, or still being made by a voice that must leave the GPU to the recognisers): the
        barge-in then cuts the answer."""
        engine = self.engine
        turn = engine.brain_turn
        carries = getattr(turn, "carries", None)
        if not self.ready() or turn is None or getattr(turn, "owner", None) != owner:
            return False
        if not callable(carries) or not hasattr(turn, "barge") or carries("speech_barge_in"):
            # An early answer whose request is still settling: the speaker goes on with it.
            return False
        child = getattr(turn, "accepted", None) or turn
        reply = getattr(child, "planned_speech", "") or ""
        request = getattr(child, "request_text", "") or getattr(turn, "candidate_text", "") or ""
        endpoint = engine.turn_endpoint
        reference = endpoint.speaker_reference() if endpoint else None
        rules = getattr(endpoint, "rules", None)
        with engine.lock:
            if engine.playback.speaking != owner or self.barge is not None or engine.closed.is_set():
                # The reply has been sent whole: nothing is left to hold.
                return False
            keep = getattr(engine.recognisers, "keep_speech", None)
            if callable(keep) and not keep(owner):
                # Its audio is still being made and cannot go on beside the new capture.
                return False
            warm, self.warm = self.warm, None
            if warm is not None and warm[0] != owner:
                warm[1].close()
                warm = None
            since = engine.playback.speaking_since
            spoken = time.monotonic() - since if since else None
            barge = Barge(
                owner,
                turn,
                reply,
                self.settled,
                engine.log,
                judge=warm[1] if warm else None,
                factory=engine.new_barge_judge,
                voice=engine.voice_hint(data.get("speaker_adjusted"), getattr(rules, "speaker", None)),
                spoken_s=spoken,
                request=request,
            )
            barge.source = engine.capture_source
            # The voice of the request this reply answers, for listening over it again.
            barge.sample = (
                reference,
                endpoint.who if endpoint else None,
                endpoint.heard() if endpoint else None,
                getattr(endpoint, "reference_samples", None),
            )
            self.barge = barge
        barge.start()
        spoken_ms = None if spoken is None else round(spoken * 1000)
        engine.log(
            "barge.paused",
            session=owner,
            spoken_ms=spoken_ms,
            reply_words=len(reply.split()),
            warm_judge=warm is not None,
            speaker_similarity=data.get("speaker_similarity"),
            speaker_adjusted=data.get("speaker_adjusted"),
        )
        mark(turn, "barge.paused", spoken_ms=spoken_ms)
        return True

    def attach(self, barge, owner, turn):
        """The request heard over the paused reply has begun on the device, as `turn`."""
        if turn is None or not hasattr(turn, "barge"):
            self.end("no_request")
            return
        turn.barge = barge

        def words():
            return getattr(turn, "latest_text", "") or getattr(turn, "second_tail", "") or ""

        barge.attach(owner, turn, words)
        mark(turn, "barge.listening", over=barge.owner)

    def end(self, why, verdict="continue"):
        """Something other than the judge ends the pause in progress (Barge.abandon)."""
        barge = self.barge
        if barge is not None:
            barge.abandon(why, verdict)

    def settled(self, barge, verdict, why):
        """The verdict on a paused reply (Barge.settle): resume it, or stop it for good.
        Called once, before its held audio is released."""
        engine = self.engine
        paused_ms = barge.paused_ms()
        try:
            # Not in the middle of a signal of the device being handled.
            with engine.packet_lock:
                # Something the device said since the verdict (a wake word, a cancel) may
                # have ended both the reply and the request heard over it: nothing resumes.
                if verdict == "ignore" and engine.asr_owner in (barge.owner, barge.next):
                    self._resume(barge, paused_ms, why)
                else:
                    self._stop(barge, paused_ms, why)
        finally:
            with engine.lock:
                if self.barge is barge:
                    self.barge = None

    def _resume(self, barge, paused_ms, why):
        engine, old, new = self.engine, barge.owner, barge.next
        if new is None:
            # The device never paused (it refused the handoff): the reply simply goes on.
            engine.log("barge.resumed", session=old, paused_ms=paused_ms, why=why, show_paused=False)
            mark(barge.turn, "barge.resumed", paused_ms=paused_ms, why=why)
            return
        if not engine.take_back(barge):
            return
        try:
            resumed = engine.tell(None, "asr", engine.adapter.resume_reply, old, new)
        except OSError:
            return
        if resumed is False:
            # The device no longer holds the reply (it said so at once): it cannot go on.
            engine.resume_rejected(old)
            return
        engine.log("barge.resumed", session=old, dropped_session=new, paused_ms=paused_ms, why=why)
        mark(barge.turn, "barge.resumed", paused_ms=paused_ms, why=why)

    def _stop(self, barge, paused_ms, why):
        engine, old = self.engine, barge.owner
        if not engine.closed.is_set():
            try:
                # The device drops what it holds of the reply, as at a barge-in without a pause.
                engine.tell(None, "asr", engine.adapter.stop_reply, old, "speech_barge_in")
            except OSError:
                pass
        engine.log("barge.stopped", session=old, next_session=barge.next, paused_ms=paused_ms, why=why)
        # Marked before the cancel, which writes the reply's turn timeline.
        mark(barge.turn, "barge.stopped", paused_ms=paused_ms, why=why)
        barge.turn.cancel(why if why in ("new_wake", "disconnect") else "speech_barge_in")

    def warm_up(self, owner):
        """A reply starts: a barge-in judge process starts with it, so that a barge-in's
        question finds it warm (a fresh one takes about 2 s to answer fast)."""
        engine = self.engine
        if not self.ready() or self.warm is not None:
            return
        try:
            judge = engine.new_barge_judge()
        except Exception as error:
            engine.log("barge.error", session=owner, error=type(error).__name__, detail=str(error)[:200])
            return
        with engine.lock:
            # Kept only while this reply is still being sent and no other is waiting.
            if self.warm is None and engine.playback.speaking == owner:
                self.warm, judge = (owner, judge), None
        if judge is not None:
            judge.close()

    def cool(self, owner):
        """The reply has been sent with no barge-in: its waiting judge process goes."""
        with self.engine.lock:
            warm = self.warm
            if warm is None or warm[0] != owner:
                return
            self.warm = None
        warm[1].close()

    def close(self):
        """The session closed: the pause ends (the reply cannot resume without the device), and
        a waiting judge process goes."""
        self.end("disconnect")
        warm, self.warm = self.warm, None
        if warm is not None:
            warm[1].close()

    def held(self, owner):
        """Whether this reply is paused (a barge-in awaits its verdict)."""
        barge = self.barge
        return barge is not None and barge.owner == owner and not barge.released.is_set()

    def wait(self, owner, cancel):
        """Wait while the reply is paused; False when it ends meanwhile."""
        while self.held(owner):
            if cancel.wait(0.01) or self.engine.closed.is_set():
                return False
        return not cancel.is_set()
