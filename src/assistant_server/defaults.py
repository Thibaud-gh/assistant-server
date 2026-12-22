"""The defaults: what `Assistant()` builds when a part is not given, and the data folder's
starter files.

Each builder checks what it needs first and, when something is missing, raises an error
that says what to run. Nothing in the data folder is ever overwritten: a file that exists
belongs to the user. Starter files are code (STARTERS), not empty files committed to the
data folder, so using the pipeline never shows up as a change in git.
"""

import ctypes
import json
import os
import re
import subprocess
import warnings

from . import models
from .config import current


class SetupError(RuntimeError):
    """A default part cannot be built here; the message says what to do."""


# Warnings PyTorch prints that change nothing here: NVML missing (PyTorch counts the GPUs
# through CUDA instead), and the second hearing's recurrent layer, whose weights PyTorch
# compacts on each call.
HARMLESS_WARNINGS = (
    "Can't initialize NVML",
    "RNN module weights are not part of single contiguous chunk of memory",
)


def hide_harmless_warnings():
    """For the commands' own output only (the library filters no warning): HARMLESS_WARNINGS."""
    for message in HARMLESS_WARNINGS:
        warnings.filterwarnings("ignore", message=re.escape(message), category=UserWarning)


# The planner.


def planner(config=None, log=None):
    """The Claude CLI planner (Sonnet, medium effort) on the `claude` command's own sign-in,
    with the services that are set up (assistant_server.services)."""
    from .planner.claude_cli import ClaudeCLIPlanner
    from .planner.claude_process import claude_env, claude_executable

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
# The oldest driver each CUDA major version runs on.
DRIVER_FOR_CUDA = {"12": 525, "13": 580}


def driver_hint(cuda, driver_file=DRIVER_FILE, library=None):
    """Lines for a GPU that PyTorch cannot use, when the NVIDIA driver is loaded (otherwise
    nothing): a driver too old for the CUDA this PyTorch was built for; else what else to
    check: CUDA_VISIBLE_DEVICES when it is set, and the driver's library (libcuda) at another
    version than its loaded kernel module, as after a driver update without a reboot.
    library: libcuda's version ("" when it is not found; None: found here)."""
    try:
        with open(driver_file) as file:
            found = re.search(r"Kernel Module\s+(\S+)", file.read())
    except OSError:
        return ""
    driver = found[1] if found else None
    needs = DRIVER_FOR_CUDA.get(str(cuda).split(".")[0])
    major = driver.split(".")[0] if driver else ""
    if needs and major.isdigit() and int(major) < needs:
        return (
            f"  The NVIDIA driver ({driver}) is too old for this PyTorch, built for CUDA {cuda} (it needs\n"
            f"  driver {needs} or newer): update the driver, or install a PyTorch built for the CUDA your\n"
            "  driver supports.\n"
        )
    lines = f"  An NVIDIA driver is loaded ({driver or 'of unknown version'}); this PyTorch is built for CUDA {cuda}.\n"
    checks = ""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        checks += (
            "  CUDA_VISIBLE_DEVICES is set (%r): it chooses which GPUs PyTorch sees. Unset it, or name\n"
            "  your GPU (0).\n" % os.environ["CUDA_VISIBLE_DEVICES"]
        )
    library = cuda_library_version() if library is None else library
    if driver and library and not same_version(driver, library):
        checks += (
            f"  The driver's library (libcuda {library}) is not the version of its loaded kernel module\n"
            f"  ({driver}), as after a driver update without a reboot: reboot.\n"
        )
    return lines + (checks or "  Check that `nvidia-smi` lists the GPU; after a driver update, reboot.\n")


def cuda_library_version(maps_file="/proc/self/maps"):
    """The version of the NVIDIA driver's library this process loads (libcuda.so.1, a link to
    libcuda.so.VERSION), or "" when it is not found."""
    try:
        ctypes.CDLL("libcuda.so.1")
        with open(maps_file) as file:
            for line in file:
                found = re.search(r"/libcuda\.so\.(\d+\.\d+(?:\.\d+)?)$", line.strip())
                if found:
                    return found[1]
    except OSError:
        pass
    return ""


def same_version(one, other):
    """595.84 and 595.84.00 are the same version; 595.84 and 595.112.07 are not."""
    numbers = lambda text: [int(part) for part in text.split(".") if part.isdigit()]  # noqa: E731
    one, other = numbers(one), numbers(other)
    width = max(len(one), len(other))
    return one + [0] * (width - len(one)) == other + [0] * (width - len(other))


# The voice.


def voice(config=None, log=None):
    """The voice: Breeze TTS 2 on the GPU (tts.breeze.BreezeVoice), speaking as the voice in use."""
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
    from .voice_profile import model_tag

    return {"model": model_tag(), "people": []}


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
