"""Where one install keeps its models and everything it learns: the data folder.

The data folder is `ASSISTANT_SERVER_DATA`, or `build/` in the working directory. It is
never part of the code: models are downloaded into it, and memories, custom
skills, people, voice profiles, the journal and recordings are written to it as
the pipeline is used. After a fresh install it is empty, and the pipeline works
with it empty (assistant_server.defaults.prepare creates the folders and starter files).
Where each thing goes inside it is `Layout` (`python -m assistant_server.models status`
prints the models' folders). An install made before this layout keeps its own with a
`layout.json` in its data folder: every `Layout` field, each a path relative to the folder.
The file travels with the data, so every process that opens the folder reads the same
layout.
"""

from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import threading
import time


@dataclass(frozen=True)
class Layout:
    """Where each kind of thing lives in the data folder, relative to it.

    The defaults are a fresh install's. A data folder with a `layout.json` (LAYOUT_FILE)
    uses the layout written there instead (Layout.of).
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

    @classmethod
    def of(cls, data):
        """The layout of the data folder `data`: its LAYOUT_FILE when there is one, else the
        defaults. The file names every field, no more and no fewer (LayoutError otherwise):
        a field added later must be written into it, never filled in silently."""
        path = Path(data) / LAYOUT_FILE
        if not path.exists():
            return cls()
        try:
            written = json.loads(path.read_text())
        except ValueError as error:
            raise LayoutError("%s is not valid JSON: %s" % (path, error)) from error
        if not isinstance(written, dict):
            raise LayoutError("%s must hold one JSON object: {field: relative path}" % path)
        names = [item.name for item in fields(cls)]
        missing = [name for name in names if name not in written]
        unknown = sorted(set(written) - set(names))
        if missing or unknown:
            raise LayoutError(
                "%s must name every Layout field, no more and no fewer:%s%s"
                % (
                    path,
                    " missing %s;" % ", ".join(missing) if missing else "",
                    " unknown %s;" % ", ".join(unknown) if unknown else "",
                )
            )
        wrong = [name for name in names if not isinstance(written[name], str) or not written[name]]
        if wrong:
            raise LayoutError("%s: %s must be relative paths (non-empty text)" % (path, ", ".join(wrong)))
        return cls(**{name: written[name] for name in names})


# A data folder's own layout, when it has one (Layout.of).
LAYOUT_FILE = "layout.json"


class LayoutError(ValueError):
    """A data folder's layout file is wrong (the message names the file and the fields)."""


@dataclass(frozen=True)
class Config:
    # The data folder (a path, or text naming one).
    data: Path
    # The folder names inside `data`. Default: the data folder's own (Layout.of: its
    # layout.json, else the defaults). Tests may give one.
    layout: Layout | None = None

    def __post_init__(self):
        object.__setattr__(self, "data", Path(self.data))
        if self.layout is None:
            object.__setattr__(self, "layout", Layout.of(self.data))

    # Models (filled by the download command).
    @property
    def asr_models(self):
        return self.data / self.layout.asr_models

    @property
    def turn_models(self):
        """Pinned CPU models: end of turn, speaker embedding (assistant_server.models)."""
        return self.data / self.layout.turn_models

    @property
    def speaker_model(self):
        """A replacement for the pinned speaker model, or None: speaker_model()."""
        return speaker_model()

    @property
    def streaming_turn(self):
        """The optional streaming end-of-turn model (endpoint.streaming_turn)."""
        return self.data / self.layout.streaming_turn

    @property
    def tts_models(self):
        """The voice's model, and its worker's log and compile caches (tts.breeze)."""
        return self.data / self.layout.tts_models

    @property
    def ten_vad(self):
        """A folder with TEN VAD's C++ runtime, for a machine where it is not a system library
        (endpoint.turn_models.load_ten_vad); ASSISTANT_SERVER_TEN_VAD_DIR overrides it."""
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


def speaker_model():
    """ASSISTANT_SERVER_SPEAKER_MODEL: an ONNX file that replaces the pinned speaker model, with
    the same input and output (`feats`, `embs`), such as the same model tuned on your own
    voices; None when it is unset or empty (the pinned model). Profiles made with one model
    are never compared with another's (voice_profile.model_tag)."""
    value = os.environ.get("ASSISTANT_SERVER_SPEAKER_MODEL")
    return Path(value) if value else None


def current():
    """The configuration of this process (read when called, so tests may set the variables)."""
    return Config(data_dir())


class EventLog:
    """`log(event, **fields)` that appends one JSON object per line to the data folder's event
    log (Config.event_log), which the dashboard reads. Give the same one to the Assistant and
    to each DeviceSession: `log = EventLog()`, `Assistant(log=log)`,
    `DeviceSession(assistant, play=..., log=log)`. It holds what was said and answered, so a
    log it creates is readable by its owner only."""

    def __init__(self, config=None):
        self.path = (config or current()).event_log
        self.lock = threading.Lock()

    def __call__(self, event, **fields):
        line = json.dumps({"at": time.time(), "event": event, **fields}, default=str)
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with os.fdopen(os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a") as out:
                out.write(line + "\n")
