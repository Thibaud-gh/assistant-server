"""First run: the data folder's layout and starter files, created only when missing.

Nothing here is ever overwritten: a file that exists belongs to the user. Starter
files are code (STARTERS), not empty files committed to the data folder, so using
the pipeline never shows up as a change in git.
"""

import json

from .config import current

# Folders the pipeline writes to (assistant_server.config.Config properties).
FOLDERS = ("asr_models", "turn_models", "session", "memory", "custom_skills", "voices", "journal", "recordings")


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
