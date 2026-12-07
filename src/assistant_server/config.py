"""Where one install keeps its models and everything it learns: the data folder.

The data folder is `ASSISTANT_SERVER_DATA`, or `build/` in the working directory. It is
never part of the code: models are downloaded into it, and memories, custom
skills, people, voice profiles, the journal and recordings are written to it as
the pipeline is used. After a fresh install it is empty, and the pipeline works
with it empty (assistant_server.defaults.prepare creates the folders and starter files).
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time


@dataclass(frozen=True)
class Config:
    data: Path
    # The speech detector (turn_models): "ten" (TEN VAD) or "silero".
    vad: str = "ten"

    # Models (filled by the download command).
    @property
    def asr_models(self):
        return self.data / "asr/models"

    @property
    def turn_models(self):
        """Pinned CPU models: VAD, end of turn, speaker embedding (assistant_server.models)."""
        return self.data / "desktop-endpoint/models"

    @property
    def streaming_turn(self):
        """The optional streaming end-of-turn model (streaming_turn)."""
        return self.turn_models / "streaming-turn"

    @property
    def tts_models(self):
        """The CPU voice's model and voices (tts.pocket)."""
        return self.data / "tts/models"

    @property
    def ten_vad(self):
        """TEN VAD's private runtime folder; ASSISTANT_SERVER_TEN_VAD_DIR overrides it."""
        return Path(os.environ.get("ASSISTANT_SERVER_TEN_VAD_DIR") or self.data / "vad-eval")

    # What the install learns (filled by using the pipeline).
    @property
    def session(self):
        """People with their names and voice profiles, the household voice."""
        return self.data / "audio-bridge/session"

    @property
    def people(self):
        return self.session / "voice-profiles.json"

    @property
    def memory(self):
        return self.data / "assistant/memory"

    @property
    def custom_skills(self):
        return self.data / "assistant/custom-skills"

    @property
    def voices(self):
        """Voice rows per request (speaker naming) and the user's own voice clips."""
        return self.data / "assistant/voices"

    @property
    def planner(self):
        """The planner's own state: its tool server configuration and sockets."""
        return self.data / "assistant/claude"

    @property
    def journal(self):
        return self.data / "assistant/review"

    @property
    def judge(self):
        """The judges' working folder (assistant_server.judges)."""
        return self.data / "assistant/judge"

    @property
    def recordings(self):
        """Recorded turns, one folder each; its session.json is the turn record (the dashboard reads it)."""
        return self.data / "asr/household"

    @property
    def event_log(self):
        """The pipeline's event log, one JSON object per line (the dashboard reads it)."""
        return self.data / "audio-bridge/assistant-events.jsonl"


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
