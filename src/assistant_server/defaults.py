"""The defaults: what `Assistant()` builds when a part is not given, and the data folder's
starter files.

Each builder checks what it needs first and, when something is missing, raises an error
that says what to run. Nothing in the data folder is ever overwritten: a file that exists
belongs to the user. Starter files are code (STARTERS), not empty files committed to the
data folder, so using the pipeline never shows up as a change in git.
"""

import json
import subprocess

from . import models
from .config import current


class SetupError(RuntimeError):
    """A default part cannot be built here; the message says what to do."""


# The planner.


def planner(config=None, log=None):
    """The Claude CLI planner (Sonnet, medium effort) on the `claude` command's own sign-in,
    with the services that are set up (assistant_server.services)."""
    from .planner.claude_cli import ClaudeCLIPlanner, claude_env, claude_executable

    config = config or current()
    executable = claude_executable()
    if not executable:
        raise SetupError(
            "The default planner runs the `claude` command (Claude Code), which is not installed.\n"
            "  Install it (https://docs.claude.com/en/docs/claude-code/setup), then run: claude auth login\n"
            "  Or give your own: Assistant(planner=...)"
        )
    try:
        done = subprocess.run(
            [executable, "auth", "status", "--json"],
            env=claude_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        signed_in = bool(json.loads(done.stdout or "{}").get("loggedIn"))
    except (OSError, subprocess.SubprocessError, ValueError):
        signed_in = False
    if not signed_in:
        raise SetupError("The `claude` command is not signed in.\n  run: claude auth login")
    return ClaudeCLIPlanner(
        model="sonnet", effort="medium", log=log or (lambda *a, **kw: None), config=config
    )


# The recogniser.


def recogniser_names(config=None):
    """The recognisers the default runs: Qwen, and the streaming second hearing (Nemotron)
    when its model is downloaded."""
    return ("qwen", "nemotron") if models.installed("nemotron", config) else ("qwen",)


def recogniser(config=None, log=None):
    """The shared recogniser (asr.recognisers.Recognisers) on the GPU."""
    config = config or current()
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError as error:
        raise SetupError(
            "The default recogniser needs PyTorch and Transformers: install the package again (pip install -e .)"
        ) from error
    if not torch.cuda.is_available():
        raise SetupError(
            "The default recogniser runs on an NVIDIA GPU with CUDA, and PyTorch sees none here.\n"
            "  Give your own: Assistant(asr=...)"
        )
    names = recogniser_names(config)
    for name in names:
        models.require(name, config, hash_files=False)
    from .asr.recognisers import Recognisers

    return Recognisers.load(log or (lambda *a, **kw: None), names=names, model_root=config.asr_models)


# The voice.


def voice(config=None, log=None):
    """The CPU voice (tts.pocket.PocketVoice)."""
    from .tts.pocket import PocketVoice

    return PocketVoice(config=config or current())


# The stores.


def memory(config=None):
    """Memories and preferences in the data folder."""
    from .memory.lists import MemoryLists

    config = config or current()
    config.memory.mkdir(parents=True, exist_ok=True)
    return MemoryLists(config.memory)


def skills(config=None):
    """The saved skills in the data folder."""
    from .skills.store import SkillStore

    return SkillStore((config or current()).custom_skills)


# The data folder.

# Folders the pipeline writes to (assistant_server.config.Config properties).
FOLDERS = (
    "asr_models",
    "turn_models",
    "memory",
    "custom_skills",
    "voices",
    "journal",
    "recordings",
)


def _people():
    from .voice_profile import MODEL

    return {"model": MODEL, "people": []}


# Starter files: Config property -> content. People start empty: speaker naming
# stays off until someone enrols (python -m assistant_server.enrol).
STARTERS = {"people": _people}


def prepare(config=None):
    """Create the data folder's folders and starter files that are missing; returns
    the paths created."""
    config = config or current()
    created = []
    for name in FOLDERS:
        path = getattr(config, name)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    for name, content in STARTERS.items():
        path = getattr(config, name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content(), indent=1) + "\n")
            created.append(path)
    return created
