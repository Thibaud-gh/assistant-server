"""Pinned publisher assets for CPU-only endpoint and speaker inference."""

from pathlib import Path
import hashlib
import json

from .config import current

DIRECTORY = current().turn_models
ASSETS = {
    "vad": {
        "file": "silero-vad.onnx",
        "bytes": 2327524,
        "revision": "066409f3d9db45a30d21dfcbf9147826ffdd7052",
        "git_blob": "80c5592ef1f4c9ede3e357bbd02eb863358a6a9d",
        "url": "https://raw.githubusercontent.com/snakers4/silero-vad/066409f3d9db45a30d21dfcbf9147826ffdd7052/src/silero_vad/data/silero_vad.onnx",
        "license": "MIT",
    },
    "speaker": {
        "file": "wespeaker-resnet34.onnx",
        "bytes": 26534127,
        "revision": "ff1ac5bca8ef11e90662b879aa923979e0bd277b",
        "sha256": "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1",
        "url": "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/resolve/ff1ac5bca8ef11e90662b879aa923979e0bd277b/voxceleb_resnet34.onnx",
        "license": "Apache-2.0",
    },
    "end": {
        "file": "smart-turn-3.2-cpu.onnx",
        "bytes": 8679182,
        "revision": "f766f81d3cfdf7737ac64aad813d91bbfd56bf93",
        "sha256": "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
        "url": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
        "license": "BSD-2-Clause",
    },
}


def verify(path, asset):
    data = Path(path).read_bytes()
    if len(data) != asset["bytes"]:
        raise ValueError("CPU turn model size mismatch: " + asset["file"])
    digest = hashlib.sha256(data).hexdigest()
    if "sha256" in asset and digest != asset["sha256"]:
        raise ValueError("CPU turn model hash mismatch: " + asset["file"])
    if "git_blob" in asset:
        git_digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if git_digest != asset["git_blob"]:
            raise ValueError("CPU turn model Git object mismatch: " + asset["file"])
    return digest


def verified_paths(directory=DIRECTORY, names=tuple(ASSETS)):
    """The paths of the named models in `directory`, each checked against its pin."""
    directory = Path(directory)
    return {
        name: directory / ASSETS[name]["file"]
        for name in names
        if verify(directory / ASSETS[name]["file"], ASSETS[name])
    }
