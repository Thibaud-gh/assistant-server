"""The computer device's turn logic: the Device callbacks of its DeviceSession, carried out on a
front end (assistant_server.examples.computer.frontend.DeviceFrontEnd, or anything with the
same calls, such as a proxy for a front end on another computer).

It is the reference device (assistant_server.devices.LocalDevice) with a real speaker:
what LocalDevice does when a reply has been sent, this device does when the reply has
really been played (the front end reports each piece of speech drained). It also keeps the
screen up to date, and declares echo cancellation only when the front end runs a canceller
strong enough to listen over the reply. Until that canceller has settled on the room,
speech over a reply does not interrupt it (`ComputerSession.barge_in_allowed`).

    front = DeviceFrontEnd(...)
    device = ComputerDevice(front)
    session = ComputerSession(device, log, assistant=assistant, asr=recogniser, ...)
    device.attach(session)
    front.start()

`gate`, when given, is asked before every new turn (`gate(device)`: None to go ahead, or a
sentence why not, shown on the screen): an integration whose recogniser serves several
devices refuses a turn while another device is talking.
"""

from __future__ import annotations

import itertools
import threading

import numpy as np

from ...devices.local import LocalDevice
from ...session import Capabilities, DeviceSession, Trigger

TRIGGERS = {"wake_word": Trigger.WAKE_WORD, "button": Trigger.BUTTON}


def capabilities(echo_cancellation):
    """What the computer device declares: the session decides when speech ends, one capture
    stream goes on across turns, interim speech is played and reported; echo cancellation
    only with a strong canceller in the device."""
    return Capabilities(
        interim_speech=True,
        early_commit=True,
        session_endpointing=True,
        continuous_capture=True,
        echo_cancellation=bool(echo_cancellation),
    )


class ComputerDevice(LocalDevice):
    def __init__(self, front, gate=None, log=print):
        super().__init__(output=None, log=log)
        self.front = front
        self.gate = gate
        self.capabilities = capabilities(front.echo_cancelling)
        # Without a canceller the microphone is silenced until the reply has really been
        # played (the session's clocks still advance). The session silences it too, until
        # output_latency_s after the last frame it sent; a reply buffered here or on a far
        # computer may play longer than that.
        self.mute_while_playing = not front.echo_cancelling
        self.playing = set()  # pieces of speech begun and not yet played to the end
        self.ids = itertools.count(1)
        self.ending = {}  # play id -> (speech, follow_up, listen_ms): ended, not yet drained
        self.unplayed = {}  # turn -> play ids sent and not yet drained or released
        self.deferred = {}  # turn -> calls waiting until the turn's speech has drained
        self.turn = None  # the turn the screen is about
        self.speaking = False
        self.lock = threading.RLock()
        self.shown = {}  # what the screen shows now, as this device last set it

    def show(self, update):
        """Update the screen with what changed: a key whose value is already shown is left
        out, and nothing is sent when nothing changed (a turn reports "thinking" from several
        stages in a row). The words heard go with their `final` flag. Pages always go."""
        with self.lock:
            changed = {k: v for k, v in update.items() if k == "page" or self.shown.get(k, self) != v}
            if "heard" in changed or "final" in changed:
                changed.update({k: update[k] for k in ("heard", "final") if k in update})
            self.shown.update(update)
        if changed:
            self.front.show(changed)

    def attach(self, session):
        super().attach(session)
        front = self.front
        front.on_audio = self.microphone
        front.on_trigger = self.trigger
        front.on_drained = lambda play_id: self._queue(self._played, play_id)
        front.on_tap = lambda name, data, state, has_state: self._queue(
            self.session.tap, name, data, state, has_state
        )
        front.on_close_screen = lambda: self._queue(self.session.close_screen)
        return self

    # Into the session (queued on the device thread, as LocalDevice does).

    def microphone(self, pcm):
        if self.mute_while_playing and (self.playing or self.speaking):
            pcm = np.zeros(len(pcm), dtype=np.int16)
        self._queue(self.session.feed, pcm)

    def trigger(self, trigger):
        """A wake word ("wake_word") or a key or button ("button"): a new turn."""
        self._queue(self._start, TRIGGERS.get(trigger, Trigger.BUTTON))

    def press(self, trigger=Trigger.BUTTON):
        self._queue(self._start, Trigger(trigger))

    def _refused(self):
        reason = self.gate(self) if self.gate is not None else None
        if reason:
            self.show({"state": "busy", "note": reason})
        return reason

    def _start(self, trigger):
        if self._refused():
            return
        # A new turn cuts the reply: what is still buffered is dropped at once.
        self.front.stop_play()
        self.speaking = False
        turn = self.session.begin(trigger)
        self.turn = turn
        self.show({"state": "listening", "heard": "", "reply": "", "note": ""})

    # Device callbacks (made with the session's lock held: never block, never call the session).

    def open_reply(self, speech):
        speech.state = next(self.ids)
        with self.lock:
            self.unplayed.setdefault(speech.turn_id, set()).add(speech.state)

    def begin_reply(self, speech):
        self.playing.add(speech.state)
        if not self.speaking:
            self.speaking = True
            self.show({"state": "speaking"})
        return True

    def send_reply_frame(self, speech, frame):
        self.front.play(speech.state, np.asarray(frame, dtype=np.int16).reshape(-1))
        return True

    def end_reply(self, speech, follow_up=False, listen_ms=None):
        with self.lock:
            self.ending[speech.state] = (speech, follow_up, listen_ms)
        self.front.end_play(speech.state)
        return True

    def release_reply(self, speech):
        # Always last. A piece that never ended (cut by a new turn) will not be reported
        # drained: forget it, and run what waited for it.
        with self.lock:
            ended = speech.state in self.ending
        if not ended:
            self.playing.discard(speech.state)
            self._queue(self._forget, speech.turn_id, speech.state)

    def stop_reply(self, turn_id, reason):
        self.front.stop_play()
        return True

    def close_mic(self, turn_id, barge_in, keep_monitoring):
        if not self.speaking:
            self.show({"state": "thinking"})
        return super().close_mic(turn_id, barge_in, keep_monitoring)

    def continue_turn(
        self, turn_id, start_sample, reason, interactive, pause_playback=False, next_turn_id=None
    ):
        if next_turn_id is not None and self.gate is not None and self.gate(self):
            return False
        accepted = super().continue_turn(
            turn_id, start_sample, reason, interactive, pause_playback, next_turn_id
        )
        if accepted:
            self.front.stop_play()
            self.show({"state": "listening", "heard": "", "reply": "", "note": ""})
        return accepted

    def show_transcript(self, turn_id, result):
        primary = getattr(getattr(self.session, "comparison", None), "primary", None)
        if not result.get("error") and (primary is None or result.get("model") == primary):
            self.show({"heard": result.get("text", ""), "final": bool(result.get("final"))})
        return True

    def show_progress(self, turn_id, event):
        stage = event.get("stage")
        if stage == "reply":
            self.show({"reply": event.get("label", "")})
        elif stage == "error":
            self.show({"note": event.get("label", "")})
        elif stage in {"asr", "gpt", "tool", "commit", "memory", "tts", "device"} and not self.speaking:
            self.show({"state": "thinking"})
        return True

    def end_turn(self, turn_id, result):
        # After the turn's speech has been played, as LocalDevice does after it was sent.
        self._queue(self._after_speech, turn_id, super().end_turn, turn_id, dict(result))
        return True

    # Speech played to the end (front end), on the device thread.

    def _played(self, play_id):
        with self.lock:
            ended = self.ending.pop(play_id, None)
        if ended is None:
            return
        speech, follow_up, listen_ms = ended
        self.playing.discard(play_id)
        LocalDevice.end_reply(self, speech, follow_up, listen_ms)
        self._forget(speech.turn_id, play_id)

    def _forget(self, turn, play_id):
        with self.lock:
            left = self.unplayed.get(turn, set())
            left.discard(play_id)
            if left:
                return
            self.unplayed.pop(turn, None)
            waiting = self.deferred.pop(turn, [])
        for call, args in waiting:
            call(*args)

    def _after_speech(self, turn, call, *args):
        with self.lock:
            if self.unplayed.get(turn):
                self.deferred.setdefault(turn, []).append((call, args))
                return
        call(*args)

    def _drained(self, turn):
        # LocalDevice's, with the follow-up capture asked through the gate.
        data = self.drains.pop(turn, None)
        if data is not None:
            self.session.playback_done(turn, data)
        if turn in self.questions:
            self.questions.discard(turn)
            if not self._refused():
                self.turn = self.session.begin(Trigger.FOLLOW_UP)
                self.speaking = False
                self.show({"state": "listening", "heard": "", "note": ""})
                return
        self._settle(turn)

    def _settle(self, turn):
        """The turn's reply is over: idle, or listening while the window after it is open."""
        with self.lock:
            if self.unplayed:
                return
        self.speaking = False
        session = self.session
        if session.session is not None:
            state = "listening"
        elif session.monitor_owner is not None and session.interactive_waiting:
            state = "listening"
        else:
            state = "idle"
        self.show({"state": state})

    def _later(self, seconds, call, *args):
        if getattr(call, "__name__", "") == "monitor_ended":
            # The window after a reply closes: show it.
            def closed(turn):
                self.session.monitor_ended(turn)
                self._settle(turn)

            return super()._later(seconds, closed, *args)
        return super()._later(seconds, call, *args)


class ComputerSession(DeviceSession):
    """A DeviceSession for the computer device: barge-in only once the device's canceller has
    settled, and the assistant's screens (skill pages, pictures) on the device's screen."""

    def barge_in_allowed(self):
        return bool(super().barge_in_allowed() and self.device.front.barge_in_ready)

    def skill_update(self, screen, owner=None):
        """The assistant shows (or clears) a screen: a skill's page, a picture, a draft."""
        self.device.show({"page": dict(screen)})
        return True

    def memory_changed(self, changes, owner=None):
        kinds = sorted({change.get("kind", "memory") for change in changes})
        self.device.show({"note": "Saved to " + " and ".join(kinds) + "."})

    def tap(self, name, data=None, state=None, has_state=False):
        """A touch on the skill's page changed its data, or the page saved its own state."""
        store = self.custom_skill_store()
        if store is None:
            return
        try:
            screen = store.navigate(name, data)
            if screen is None:
                store.tap(name, data, state=state, has_state=has_state)
                return
        except ValueError as error:
            self.log("skill.screen_rejected", name=name, error=str(error)[:120])
            screen = store.screen()
        self.skill_update(screen)

    def close_screen(self):
        store = self.custom_skill_store()
        self.skill_update(store.close() if store is not None else {"status": "closed", "revision": 0})
