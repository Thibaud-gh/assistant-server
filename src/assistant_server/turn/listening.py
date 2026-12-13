"""`SkillListening`: the open hand-written skill's listener hears the request as it comes.

Each hearing of a request (a recogniser's streaming text, its final, the words planned) is
offered to the open saved skill's listener (skills.listeners) when the device takes heard
values (its session has `skill_hearing` and `skill_heard`). The first value it takes goes
to the page at once, before the end of speech is confirmed, the resume judge, the speaker
check or the planner; the request then ends in silence at its next end of speech, without
waiting for the main recogniser (SpeculativeTurn.value_taken, Planning.taken), and the
device listens on. A listener that does not take a hearing changes nothing.
"""

RATE = 16000


class SkillListening:
    def __init__(self, turn):
        self.turn = turn
        # (name, hear, data) of the open skill's listener, or False: looked up once a request.
        self.found = None

    def _listener(self):
        if self.found is None:
            turn = self.turn
            store = getattr(turn.assistant, "custom_skills", None)
            find = getattr(store, "listener", None)
            ready = getattr(turn.session, "skill_hearing", False) and callable(find)
            self.found = (find() if ready else None) or False
        return self.found

    def taken(self):
        """The value already handed to the page in this request, or None."""
        return getattr(self.turn, "heard_value", None)

    def hear(self, text, model, final, at_end, samples=None, ends=True):
        """Offer one hearing to the listener. Returns the value taken now, else None. Locks the
        request's turn (it may be called from any recogniser's thread). `ends`: a value taken
        ends the request (False for the words of a plan, which ends it itself)."""
        turn = self.turn
        if not str(text).strip():
            return None
        with turn.lock:
            if self.taken() is not None:
                return None
            found = self._listener()
            if not found:
                return None
            name, hear, data = found
            from ..skills.listeners import Hearing

            hearing = Hearing(
                text,
                model,
                model == getattr(turn.assistant, "primary_asr", None),
                bool(final),
                bool(at_end),
                ms=round(samples * 1000 / RATE) if type(samples) is int else None,
                data=data,
                speaker=lambda: (turn.speaker() or {}).get("name"),
            )
            try:
                value = hear(hearing)
            except Exception as error:
                # The skill's own code failed: the request goes on as if it were not its.
                turn.mark("skill.listener_failed", error=repr(error)[:200])
                return None
            if value is None:
                return None
            turn.heard_value = value
            turn.heard_text = text
        turn.session.skill_heard(name, value, text, turn.owner, ms=hearing.ms)
        turn.mark(
            "skill.heard",
            value=value,
            model=model,
            final=bool(final),
            at_end=bool(at_end),
            audio_ms=hearing.ms,
        )
        end = getattr(turn, "value_taken", None)
        if ends and callable(end):
            end()
        return value
