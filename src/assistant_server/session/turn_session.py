"""`TurnSession`: what an assistant's turn asks of the session it runs on.

A turn (turn.SpeculativeTurn, made by `Assistant.begin(session, turn_id)`) hears its request, plans
and answers through these names and no others. `TurnEngine` is the session every device has; it
answers for the device through its adapter. The names below that have a value of their own are
what a device may lack: its engine, or a stand-in for tests, sets those it has.

Calls come from the turn's own threads, some with the turn's lock held. A turn that has been
superseded is refused: False, or RuntimeError from `refresh_input` and `commit_input`; OSError
once the session is closed.
"""

from __future__ import annotations


class TurnSession:
    # How this turn's capture began: a Trigger's value, or "bargein".
    capture_source = "wakeword"
    # The turn's recording, or None: its `data` (a dict saved with it) and pipeline_event(event).
    recording = None
    # The device's state and actions: gateway.dispatch(request) -> {"status", "state"}.
    gateway = None

    # ---- hearing and committing ------------------------------------------------------------

    # refresh_input(owner, revision): ask the main recogniser for the words so far (up to the
    # proposed end of speech), published like any transcript, with `revision`; returns up to which
    # sample of the capture they must reach. None: a ready plan is answered as it was heard.
    refresh_input = None

    def commit_input(self, owner, cancel):
        """The turn is about to answer: close its capture, and return once it is closed."""
        raise NotImplementedError

    def speaker(self):
        """Who the request's voice was recognised as ({"id", "name"}), or None."""
        return None

    def people(self):
        """The people the session can recognise ([{"id", "name"}])."""
        return []

    def cross_talk(self):
        """Whether this capture sounds like people talking to each other."""
        return False

    def assistant_likeness(self):
        """How much this capture sounds like the assistant's own voice (0..1), or None."""
        return None

    # ---- answering -------------------------------------------------------------------------

    # False while what is said near the device is for someone else (a call on its screen):
    # no speech is then heard after a reply without the wake word (see offer_listening).
    listens_after_reply = True

    def stream_speech(self, chunks, owner, cancel, follow_up=False, intermediate=False, listen_ms=None):
        """Play `chunks` (int16 at 16 kHz, as they are made) and return once they are sent.
        `follow_up`: the reply asks something, a capture opens after it. `intermediate`: more
        speech follows; returns once it has been heard. `listen_ms`: as offer_listening."""
        raise NotImplementedError

    def offer_listening(self, owner, quiet_ms):
        """After this turn's reply, more speech needs no wake word for `quiet_ms`."""
        raise NotImplementedError

    def event(self, name, data=None, owner=None, scope="audio"):
        """ "assistant.event": a progress line of the turn; "assistant.done": the turn has ended.
        Refused (False) unless `owner` still owns the speaker (scope "audio") or the capture
        ("asr")."""
        raise NotImplementedError

    def show_ignored(self, owner, reason):
        """What was said was not taken as a request ("cross_talk"): the device may show it."""

    # ---- a device with a screen ------------------------------------------------------------

    # skill_update(screen, owner=None): draw a skill's, a picture's or a card's screen.
    skill_update = None
    # memory_changed(changes, owner): what was saved or forgotten, for the device to name.
    memory_changed = None
    # Whether the device serves the page libraries that were declared (skills.pages).
    page_libraries = False
    # Whether the page on screen takes what its skill's listener hears (turn.listening), through
    # skill_heard(name, value, words, owner=None, ms=None).
    skill_hearing = False
    skill_heard = None
