"""One request from the moment listening starts: hearing, rules, planner, actions, speech.

`AssistantTurn` plans and answers one transcript. `SpeculativeTurn` is the turn of a
session that decides end of speech itself: a plan starts at each end-of-speech
proposal, read-only, behind a closed gate, and is replaced while the speaker goes on;
a rule's answer is spoken at once and the request may still continue (settle, carry);
a ready plan is committed when the recogniser confirms its words. What the assistant can
do beyond talking is its features (assistant_server.features), asked at each step.

The modules:
    assistant_turn  AssistantTurn: one transcript planned and answered
    speculative     SpeculativeTurn: plans while the speaker may go on
    carry           Carry: a request cut short, continued as one sentence
    judging         ResumeJudging: whether more sound adds to a request already planned
    confirmation    Confirmation: when a speculative turn's ready plan is committed
    commit          Commit: from a ready plan to carried out (actions, memories)
    planning        Planning: from a transcript to a plan ready to commit (Answer)
    record          TurnRecord: what a turn reports (progress, timeline, sign, history)
    reply           Reply: saying the answer, or that something went wrong
    router          Router: where a request goes (a rule, the planner, a lone stop)
    text            joining, comparing and checking transcripts
    limits          every time limit of a turn
"""

from .assistant_turn import AssistantTurn
from .carry import Carry
from .commit import Commit
from .confirmation import Confirmation, TranscriptUnconfirmed
from .judging import ResumeJudging
from .planning import Answer, Planning
from .record import EVENT_NAMES, TurnRecord
from .reply import Reply
from .router import Lane, Route, Router
from .speculative import SpeculativeTurn
from .text import echo_of, ends_unfinished, join_request, plan_text_key, second_view, transcript_key

__all__ = [
    "EVENT_NAMES",
    "Answer",
    "AssistantTurn",
    "Carry",
    "Commit",
    "Confirmation",
    "Lane",
    "Planning",
    "Reply",
    "ResumeJudging",
    "Route",
    "Router",
    "SpeculativeTurn",
    "TranscriptUnconfirmed",
    "TurnRecord",
    "echo_of",
    "ends_unfinished",
    "join_request",
    "plan_text_key",
    "second_view",
    "transcript_key",
]
