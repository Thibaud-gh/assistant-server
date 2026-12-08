"""The defaults: what `Assistant()` builds when a part is not given, and the data folder's
starter files.

Each builder checks what it needs first and, when something is missing, raises an error
that says what to run. Nothing in the data folder is ever overwritten: a file that exists
belongs to the user. Starter files are code (STARTERS), not empty files committed to the
data folder, so using the pipeline never shows up as a change in git.
"""

import json
import re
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


# The recognisers the default runs: Qwen, whose transcript is planned, and the streaming
# second hearing (Nemotron), whose words the resume rule counts and the planner weighs.
RECOGNISERS = ("qwen", "nemotron")


def recogniser(config=None, log=None):
    """The shared recognisers (asr.recognisers.Recognisers: RECOGNISERS) on the GPU."""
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
            + driver_hint(torch.version.cuda)
            + "  Give your own: Assistant(asr=...)"
        )
    for name in RECOGNISERS:
        models.require(name, config, hash_files=False)
    from .asr.recognisers import Recognisers

    return Recognisers.load(log or (lambda *a, **kw: None), names=RECOGNISERS, model_root=config.asr_models)


# The NVIDIA kernel driver writes its version here once it is loaded.
DRIVER_FILE = "/proc/driver/nvidia/version"


def driver_hint(cuda, driver_file=DRIVER_FILE):
    """A line for a GPU that PyTorch cannot use: when the NVIDIA driver is loaded, its
    version and the CUDA this PyTorch was built for (a driver too old for it is the usual
    cause); otherwise nothing."""
    try:
        with open(driver_file) as file:
            found = re.search(r"Kernel Module\s+(\S+)", file.read())
    except OSError:
        return ""
    driver = found[1] if found else "of unknown version"
    needs = " (CUDA 13 needs driver 580 or newer)" if str(cuda).startswith("13.") else ""
    return (
        f"  An NVIDIA driver is loaded ({driver}), but this PyTorch is built for CUDA {cuda}{needs}:\n"
        "  update the driver, or install a PyTorch built for the CUDA your driver supports.\n"
    )


# The voice.


def voice(config=None, log=None):
    """The voice: Breeze TTS 2 on the GPU, speaking as Young Velvet (tts.breeze.BreezeVoice)."""
    from .tts.breeze import BreezeVoice

    return BreezeVoice(config=config or current(), log=log)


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
    the paths created. What it creates is its owner's only (folders 0700, files 0600):
    recordings, people and memories are personal."""
    config = config or current()
    created = []
    if not config.data.exists():
        config.data.mkdir(parents=True, mode=0o700)
        created.append(config.data)
    for name in FOLDERS:
        path = getattr(config, name)
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            created.append(path)
    for name, content in STARTERS.items():
        path = getattr(config, name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.write_text(json.dumps(content(), indent=1) + "\n")
            path.chmod(0o600)
            created.append(path)
    return created
