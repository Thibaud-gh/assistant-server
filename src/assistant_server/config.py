"""Where one install keeps its models and everything it learns: the data folder.

The data folder is `ASSISTANT_SERVER_DATA`, or `build/` in the working directory. It is
never part of the code: models are downloaded into it, and memories, custom
skills, people, voice profiles, the journal and recordings are written to it as
the pipeline is used. After a fresh install it is empty, and the pipeline works
with it empty (assistant_server.defaults.prepare creates the folders and starter files).
Where each thing goes inside it is `Layout` (`python -m assistant_server.models status`
prints the models' folders).
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time


@dataclass(frozen=True)
class Layout:
    """Where each kind of thing lives in the data folder, relative to it.

    The defaults are a fresh install's. An install that keeps another layout (folders made
    before this one) declares it once, at start, with `use_layout(Layout(...))`.
    """

    # Models (filled by the download command).
    asr_models: str = "models/asr"
    turn_models: str = "models/turn"
    streaming_turn: str = "models/streaming-turn"
    tts_models: str = "models/tts"
    ten_vad: str = "models/ten-vad"
    # What the install learns (filled by using the pipeline).
    people: str = "people/people.json"
    memory: str = "memory"
    custom_skills: str = "skills"
    voices: str = "voices"
    planner: str = "planner"
    journal: str = "journal"
    judge: str = "judge"
    recordings: str = "recordings"
    event_log: str = "events.jsonl"


_LAYOUT = Layout()


def use_layout(layout):
    """Make `layout` the data folder layout of every Config this process builds from now on
    (process-wide, like text_norm.set_wake_words)."""
    global _LAYOUT
    _LAYOUT = layout


@dataclass(frozen=True)
class Config:
    data: Path
    # The speech detector (endpoint.turn_models): "ten" (TEN VAD) or "silero".
    vad: str = "ten"
    # The folder names inside `data` (Layout; default: the one use_layout() declared).
    layout: Layout = field(default_factory=lambda: _LAYOUT)

    # Models (filled by the download command).
    @property
    def asr_models(self):
        return self.data / self.layout.asr_models

    @property
    def turn_models(self):
        """Pinned CPU models: VAD, end of turn, speaker embedding (assistant_server.models)."""
        return self.data / self.layout.turn_models

    @property
    def streaming_turn(self):
        """The optional streaming end-of-turn model (endpoint.streaming_turn)."""
        return self.data / self.layout.streaming_turn

    @property
    def tts_models(self):
        """The CPU voice's model and voices (tts.pocket)."""
        return self.data / self.layout.tts_models

    @property
    def ten_vad(self):
        """TEN VAD's private runtime folder; ASSISTANT_SERVER_TEN_VAD_DIR overrides it."""
        return Path(os.environ.get("ASSISTANT_SERVER_TEN_VAD_DIR") or self.data / self.layout.ten_vad)

    # What the install learns (filled by using the pipeline).
    @property
    def people(self):
        """People with their names and voice signatures (python -m assistant_server.enrol)."""
        return self.data / self.layout.people

    @property
    def memory(self):
        return self.data / self.layout.memory

    @property
    def custom_skills(self):
        return self.data / self.layout.custom_skills

    @property
    def voices(self):
        """Voice rows per request (speaker naming) and the user's own voice clips."""
        return self.data / self.layout.voices

    @property
    def planner(self):
        """The planner's own state: its tool server configuration and sockets."""
        return self.data / self.layout.planner

    @property
    def journal(self):
        return self.data / self.layout.journal

    @property
    def judge(self):
        """The judges' working folder (assistant_server.judges)."""
        return self.data / self.layout.judge

    @property
    def recordings(self):
        """Recorded turns, one folder each; its session.json is the turn record (the dashboard reads it)."""
        return self.data / self.layout.recordings

    @property
    def event_log(self):
        """The pipeline's event log, one JSON object per line (the dashboard reads it)."""
        return self.data / self.layout.event_log


def data_dir():
    """The data folder: ASSISTANT_SERVER_DATA, else build/ in the working directory."""
    return Path(os.environ.get("ASSISTANT_SERVER_DATA") or Path.cwd() / "build")


def current():
    """The configuration of this process (read when called, so tests may set the variables):
    the data folder, and the speech detector (ASSISTANT_SERVER_VAD, default "ten")."""
    return Config(data_dir(), vad=os.environ.get("ASSISTANT_SERVER_VAD") or "ten")


class EventLog:
    """`log(event, **fields)` that appends one JSON object per line to the data folder's event
    log (Config.event_log), which the dashboard reads. Give the same one to the Assistant and
    to each DeviceSession: `log = EventLog()`, `Assistant(log=log)`,
    `DeviceSession(assistant, play=..., log=log)`."""

    def __init__(self, config=None):
        self.path = (config or current()).event_log
        self.lock = threading.Lock()

    def __call__(self, event, **fields):
        line = json.dumps({"at": time.time(), "event": event, **fields}, default=str)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as out:
                out.write(line + "\n")
