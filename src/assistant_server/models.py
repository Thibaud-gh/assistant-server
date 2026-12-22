"""The models: where each comes from, its licence, and the command that fetches them.

No model is bundled with the package. Each is downloaded from its publisher, at a pinned
revision, into the data folder (assistant_server.config), and every file is checked
against its pinned size and SHA-256:

    python -m assistant_server.models status            # what is there (--verify: hash it)
    python -m assistant_server.models download          # every model
    python -m assistant_server.models download --only voice

Each model's licence is between you and its publisher: the command prints it with the
source before downloading.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

from .config import current

USER_AGENT = "assistant-server-models"


@dataclass(frozen=True)
class File:
    path: str
    url: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Model:
    name: str
    what: str
    # The Config property of its folder, and the folder below it ("" for the folder itself).
    home: str
    sub: str
    licence: str
    source: str
    files: tuple
    # A recogniser: its folder gets download-manifest.json (the model, its revision, its files).
    repository: str | None = None
    revision: str | None = None

    def folder(self, config=None):
        base = getattr(config or current(), self.home)
        return base / self.sub if self.sub else base

    @property
    def size(self):
        return sum(f.bytes for f in self.files)


def huggingface(repository, revision, files):
    """Files of a Hugging Face repository at one revision: (path in the repository, size,
    SHA-256[, path in the model's folder])."""
    out = []
    for item in files:
        path, size, digest = item[:3]
        url = "https://huggingface.co/%s/resolve/%s/%s" % (repository, revision, path)
        out.append(File(item[3] if len(item) > 3 else path, url, size, digest))
    return tuple(out)


QWEN = ("Qwen/Qwen3-ASR-1.7B-hf", "bcd2b5b7f32b480ab5790554cfa8347f246a14f3")
NEMOTRON = ("nvidia/nemotron-speech-streaming-en-0.6b", "ebe59e5a817142986528bbbee5dba8db7b38ed50")
STREAMING_TURN = ("strangelab/streaming-turn-detection-onnx", "8c4e53f0c70da7d9127b2180e3ac30bde5e9b7c5")
VOICE = ("BreezeBlue/Breeze-TTS-2", "3e28c5151381a722f1d8661b4118c298caa77aa4")

MODELS = {
    "qwen": Model(
        "qwen",
        "speech recogniser (GPU)",
        "asr_models",
        "qwen",
        "Apache-2.0",
        "https://huggingface.co/" + QWEN[0],
        huggingface(
            *QWEN,
            [
                ("README.md", 16538, "427b9a6a4a32477e9df8790ef92f5cbcde790ee148ee5dd8c36f77d9556998a2"),
                (
                    "chat_template.jinja",
                    1434,
                    "f50e6b694fbf4a683206e37869990d68333fe95d285730f084c838a34b0d98c2",
                ),
                ("config.json", 2399, "117ac8e63e2af7cae3665e5a632d6eb03f5f384915519ceb6403c15ec6533f63"),
                (
                    "generation_config.json",
                    165,
                    "9939fc9388b79bd70757f938b87381e817173d6a6158f5af6506c0b73e775c3c",
                ),
                (
                    "model.safetensors",
                    4076193080,
                    "2db53c7d81bd9b8cbc6a074e89be2c968a0d373fb4ee68bb1b1e14f7042dfee1",
                ),
                (
                    "processor_config.json",
                    487,
                    "bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a",
                ),
                (
                    "tokenizer.json",
                    11429653,
                    "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05",
                ),
                (
                    "tokenizer_config.json",
                    998,
                    "945e980986de2ca7768f3326bfdbb4fbea3406f972b8ae0be233089f2b253c11",
                ),
            ],
        ),
        repository=QWEN[0],
        revision=QWEN[1],
    ),
    "nemotron": Model(
        "nemotron",
        "streaming second hearing (GPU)",
        "asr_models",
        "nemotron",
        "NVIDIA Open Model License",
        "https://huggingface.co/" + NEMOTRON[0],
        huggingface(
            *NEMOTRON,
            [
                ("README.md", 25987, "7701f4b2f1c16542c8ceb2b3a61dd144032898c17f4dc9cc1bbecda6972edec8"),
                ("bias.md", 510, "39e6946fc24c38a9465843b43d24a7b58c4edb62f4b48a5c8d6a4b0e60a575f4"),
                ("config.json", 1284, "dffe850bc79ad2b0f8117804502b24d2c4a445aafbed4c1e40f8d78e0cb44065"),
                (
                    "explainability.md",
                    2180,
                    "61fef25aef4c9eb07de62c5af97f2a313d05facc39ea24ed1f524b6798819c3b",
                ),
                (
                    "generation_config.json",
                    192,
                    "6ce531b39df8046cc8dbbe29dc64458b72972011d4717e160e6efb2c1af198d1",
                ),
                (
                    "model.safetensors",
                    2472413604,
                    "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473",
                ),
                ("privacy.md", 1902, "11b539ce3b6bafc829628ce26b8fdb23ee6783b5ca66380b342c9291ee79bdde"),
                (
                    "processor_config.json",
                    525,
                    "cf35efc9abdd0963db7e96967f8a91d9c8243803b9f6bbd900aa936ee3ce42f3",
                ),
                ("safety.md", 737, "644108dc43bfab59a5ed3da41cbaf3e0fdb85a004dad5cbeafef76d3a1817a40"),
                (
                    "tokenizer.json",
                    400216,
                    "60dc0361763fa3cd62df60f34fca3e61134676a939967853931db5f3869b2db2",
                ),
                (
                    "tokenizer_config.json",
                    270,
                    "0665bee664daf39a155e5ee013bb1d885c58b4901994abc07b9a6b3904cce132",
                ),
            ],
        ),
        repository=NEMOTRON[0],
        revision=NEMOTRON[1],
    ),
    "speaker": Model(
        "speaker",
        "speaker model (CPU)",
        "turn_models",
        "",
        "Apache-2.0",
        "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34",
        huggingface(
            "Wespeaker/wespeaker-voxceleb-resnet34",
            "ff1ac5bca8ef11e90662b879aa923979e0bd277b",
            [
                (
                    "voxceleb_resnet34.onnx",
                    26534127,
                    "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1",
                    "wespeaker-resnet34.onnx",
                )
            ],
        ),
    ),
    "end": Model(
        "end",
        "end-of-turn model (CPU)",
        "turn_models",
        "",
        "BSD-2-Clause",
        "https://huggingface.co/pipecat-ai/smart-turn-v3",
        huggingface(
            "pipecat-ai/smart-turn-v3",
            "f766f81d3cfdf7737ac64aad813d91bbfd56bf93",
            [
                (
                    "smart-turn-v3.2-cpu.onnx",
                    8679182,
                    "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
                    "smart-turn-3.2-cpu.onnx",
                )
            ],
        ),
    ),
    "streaming-turn": Model(
        "streaming-turn",
        "streaming end-of-turn model (CPU)",
        "streaming_turn",
        "",
        "Apache-2.0 (keep its NOTICE)",
        "https://huggingface.co/" + STREAMING_TURN[0],
        huggingface(
            *STREAMING_TURN,
            [
                ("encode.onnx", 21244293, "00af7d95990c88f343c2bc2144cc75faf867e27e50e898636e85671538a73df6"),
                ("decide.onnx", 298981, "cbe6bfd3edd7cc009f425767ee0d74036043fe32de795a5252928eaa6d682ee6"),
                ("frontend.npz", 2189, "9064ebf4552e0ba20bb6d0ea709217e9c3f1c4a232e3da8492b301512a05010b"),
                ("config.json", 634, "533c3e86fcfd87491675c64f91acac0ab7ac3e856256d833ae41e985db9c5586"),
                ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
                ("NOTICE", 1977, "1b5e92d065b2dfbb6576de151f32fdb616625bbae3e3175f4ca0897252d117a3"),
            ],
        ),
    ),
    "voice": Model(
        "voice",
        "voice (GPU): Breeze TTS 2, styles and vocal events, the voice 'Young Velvet'",
        "tts_models",
        "breeze-tts-2",
        "BreezeBlue Research and Non-Commercial License: the weights, and the audio they make, for "
        "research and non-commercial use only (its LICENSE comes with them)",
        "https://huggingface.co/" + VOICE[0],
        huggingface(
            *VOICE,
            [
                ("LICENSE", 18719, "f158b88cd51473925e1ce8c39f4c7c9e419304ad71371896c4ff18fa1351dca2"),
                ("README.md", 9818, "0d15450e77dae7a606ce692d904d25e508111187ec95f14901d7d848e8ad5a19"),
                ("config.json", 10161, "57849eb756ca1602efe89afcc5c70379dd127f8deeb9f655204d4340190ea929"),
                (
                    "generation_config.json",
                    251,
                    "2ef3f2c0ab8d9ad241059138a795433c5410fd9954efb9625674ecd2a9529434",
                ),
                (
                    "model.safetensors.index.json",
                    109004,
                    "19977e3d96bb502ed3165b48adff094f6bd71ec3d349940d1a3ba6a0060bd5e3",
                ),
                (
                    "model-00001-of-00002.safetensors",
                    4961989890,
                    "abf813781256e10cbe81f2dbb415f897556225d4dfa0282d67aa8ea164e114a9",
                ),
                (
                    "model-00002-of-00002.safetensors",
                    2004567152,
                    "36aa73b1a11361e1774db90d9c63c63303b294c022de112aa51904d940edcef1",
                ),
                (
                    "special_tokens_map.json",
                    886,
                    "194f265bb588d142a16f27d9576104eb3dab3d7ba9961541d2d6e3d5e77e6470",
                ),
                (
                    "tokenizer.json",
                    33386945,
                    "d3ec9ac3eb2392389b9f5112e85d8b43316494addb587ba7b7a9d61eac23af96",
                ),
                (
                    "tokenizer_config.json",
                    1157960,
                    "2c084fd6725c2284e8aa6da095a8d036d48fe79665595bfcd50371821b620e44",
                ),
                (
                    "audio_tokenizer/config.json",
                    2336,
                    "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167",
                ),
                (
                    "audio_tokenizer/configuration.json",
                    76,
                    "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd",
                ),
                (
                    "audio_tokenizer/model.safetensors",
                    682293092,
                    "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
                ),
                (
                    "audio_tokenizer/preprocessor_config.json",
                    234,
                    "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb",
                ),
            ],
        ),
        repository=VOICE[0],
        revision=VOICE[1],
    ),
}


class MissingModel(FileNotFoundError):
    """A model the assistant needs is not in the data folder (the message says what to run)."""


def command(name, config=None):
    """The command that downloads `name` into this data folder."""
    config = config or current()
    prefix = "ASSISTANT_SERVER_DATA=%s " % config.data if "ASSISTANT_SERVER_DATA" in os.environ else ""
    return prefix + "python -m assistant_server.models download --only " + name


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def file_state(model, file, config=None, hash_files=False, folder=None):
    """ "ok", "missing", "wrong size" or (hash_files) "wrong hash"."""
    path = Path(folder or model.folder(config)) / file.path
    if not path.is_file():
        return "missing"
    if path.stat().st_size != file.bytes:
        return "wrong size"
    if hash_files and digest(path) != file.sha256:
        return "wrong hash"
    return "ok"


def state(name, config=None, hash_files=False):
    """ "ok" when every file of the model is there (and hashes right with hash_files), or
    the first problem found ("wrong size", "wrong hash"), else "missing", or "partial (X of
    Y)" when a download stopped part of the way (finished files and `.part` files count)."""
    model = MODELS[name]
    folder = model.folder(config)
    have, missing = 0, False
    for file in model.files:
        found = file_state(model, file, config, hash_files)
        if found == "ok":
            have += file.bytes
        elif found == "missing":
            missing = True
            partial = folder / (file.path + ".part")
            if partial.is_file():
                have += min(partial.stat().st_size, file.bytes)
        else:
            return found
    if not missing:
        return "ok"
    return "partial (%s of %s)" % (size_label(have), size_label(model.size)) if have else "missing"


def remaining(name, config=None):
    """The bytes a download of the model still has to fetch (a `.part` file is gone on with)."""
    model = MODELS[name]
    total = 0
    for file in model.files:
        if file_state(model, file, config) != "ok":
            partial = model.folder(config) / (file.path + ".part")
            total += file.bytes - (min(partial.stat().st_size, file.bytes) if partial.is_file() else 0)
    return total


def require(name, config=None, hash_files=True, folder=None):
    """The model's folder (`folder`, else its place in the data folder), after checking its
    files (sizes and hashes); MissingModel says what to run when they are missing or wrong."""
    model = MODELS[name]
    folder = Path(folder or model.folder(config))
    for file in model.files:
        found = file_state(model, file, config, hash_files, folder)
        if found != "ok":
            raise MissingModel(
                "The %s (%s) is %s in %s: %s\n  run: %s"
                % (model.what, name, found, folder, file.path, command(name, config))
            )
    return folder


# A file at least this large shows its progress, every PROGRESS_STEP of it or every
# PROGRESS_SECONDS, whichever comes first (a slow link still shows it moving).
PROGRESS_FROM = 50_000_000
PROGRESS_STEP = 0.05
PROGRESS_SECONDS = 30
# A download that times out or loses its connection goes on where it stopped, this many
# times in all, RETRY_WAIT seconds apart, before the command gives up.
ATTEMPTS = 5
RETRY_WAIT = 10


def fetch(file, target, log=print):
    """Download one file to `target`, checking its size and hash before it replaces anything.

    The bytes go to `<target>.part` first. A download cut short leaves that file, and the
    next one asks the publisher for the rest only (an HTTP Range request); a publisher that
    sends the whole file again starts it over. A file that fails its size or hash check is
    deleted. Large files print a progress line, with the rate, every PROGRESS_STEP of the file
    or PROGRESS_SECONDS."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    have = partial.stat().st_size if partial.is_file() else 0
    if have > file.bytes:
        partial.unlink()
        have = 0
    headers = {"User-Agent": USER_AGENT}
    if 0 < have < file.bytes:
        headers["Range"] = "bytes=%d-" % have
    result = hashlib.sha256()
    try:
        if have < file.bytes:
            request = urllib.request.Request(file.url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                if have and getattr(response, "status", None) != 206:
                    have = 0  # the whole file came again
                if have:
                    log("    resuming at %s of %s" % (size_label(have), size_label(file.bytes)))
                    with partial.open("rb") as kept:
                        for chunk in iter(lambda: kept.read(4 * 1024 * 1024), b""):
                            result.update(chunk)
                total, shown = have, int(have / file.bytes / PROGRESS_STEP)
                since, counted = time.monotonic(), total
                with partial.open("ab" if have else "wb") as output:
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > file.bytes:
                            raise ValueError("%s is larger than its pinned size" % file.path)
                        result.update(chunk)
                        output.write(chunk)
                        step = int(total / file.bytes / PROGRESS_STEP)
                        took = time.monotonic() - since
                        if file.bytes >= PROGRESS_FROM and (step > shown or took >= PROGRESS_SECONDS):
                            log(
                                "    %3d%%  %s of %s, %.1f MB/s"
                                % (
                                    100 * total // file.bytes,
                                    size_label(total),
                                    size_label(file.bytes),
                                    (total - counted) / max(took, 1e-3) / 1e6,
                                )
                            )
                            shown, since, counted = step, time.monotonic(), total
        else:
            with partial.open("rb") as kept:
                for chunk in iter(lambda: kept.read(4 * 1024 * 1024), b""):
                    result.update(chunk)
        total = partial.stat().st_size
        if total < file.bytes:
            # Kept: the next download goes on from here.
            raise ConnectionError(
                "%s: the download stopped at %d of %d bytes" % (file.path, total, file.bytes)
            )
        if result.hexdigest() != file.sha256:
            raise ValueError("%s: SHA-256 does not match its pin" % file.path)
        partial.replace(target)
    except ValueError:
        # Not what was pinned: nothing of it is kept.
        partial.unlink(missing_ok=True)
        raise


def download(name, config=None, log=print):
    """Fetch the model's files that are missing or wrong; returns its folder."""
    model = MODELS[name]
    folder = model.folder(config)
    for file in model.files:
        target = folder / file.path
        if target.is_file() and target.stat().st_size == file.bytes and digest(target) == file.sha256:
            continue
        log("  %s (%s)" % (file.path, size_label(file.bytes)))
        for attempt in range(1, ATTEMPTS + 1):
            try:
                fetch(file, target, log)
                break
            except (OSError, http.client.HTTPException) as error:
                if attempt == ATTEMPTS or not dropped(error):
                    raise
                log(
                    "    %s; going on in %d s (attempt %d of %d)" % (error, RETRY_WAIT, attempt + 1, ATTEMPTS)
                )
                time.sleep(RETRY_WAIT)
    if model.repository:
        manifest = {
            "model": model.repository,
            "revision": model.revision,
            "files": {f.path: {"bytes": f.bytes, "sha256": f.sha256} for f in model.files},
        }
        (folder / "download-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def dropped(error):
    """A timeout or a lost connection, which the next attempt resumes; not an answer from
    the publisher (an HTTP error) or a local problem (a full disk)."""
    if isinstance(error, urllib.error.HTTPError):
        return False
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    return isinstance(error, (TimeoutError, ConnectionError, http.client.IncompleteRead))


def size_label(count):
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if count >= scale:
            return "%.1f %s" % (count / scale, unit)
    return "%d B" % count


def place(model, config=None):
    """The model's folder, relative to the data folder when it is inside it."""
    config = config or current()
    folder = model.folder(config)
    return folder.relative_to(config.data) if folder.is_relative_to(config.data) else folder


def describe(model, config=None):
    return "%s: %s, %s\n  licence: %s\n  source: %s\n  folder: %s" % (
        model.name,
        model.what,
        size_label(model.size),
        model.licence,
        model.source,
        place(model, config),
    )


def ten_vad_line():
    """The speech detector comes from the ten-vad package, not a download."""
    try:
        from .endpoint.turn_models import TenVadStream

        TenVadStream()
        found = "ok"
    except Exception as error:
        found = "does not load: %s" % str(error)[:300]
    return (
        "ten-vad: speech detector (CPU), from the ten-vad package: "
        + found
        + (
            "\n  licence: Apache-2.0 with additional conditions\n  source: https://github.com/TEN-framework/ten-vad"
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.models", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="what is downloaded")
    status.add_argument("--verify", action="store_true", help="also check every file's SHA-256")
    fetch_parser = commands.add_parser("download", help="fetch models from their publishers")
    fetch_parser.add_argument("--only", nargs="+", choices=sorted(MODELS), help="these models only")
    commands.add_parser("list", help="every model, its licence and source")
    args = parser.parse_args(argv)
    # Each line shows at once, also when the output goes to a file or a pipe.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    config = current()
    print("data folder: %s" % config.data)
    if args.command == "list":
        for model in MODELS.values():
            print(describe(model, config))
        print(ten_vad_line())
        return 0
    if args.command == "status":
        missing, partial = [], False
        for model in MODELS.values():
            found = state(model.name, config, args.verify)
            if found != "ok":
                missing.append(model.name)
                partial = partial or found.startswith("partial")
            print("%-15s %-11s %-22s %s" % (model.name, found, place(model, config), model.what))
        print(ten_vad_line().split("\n")[0])
        if missing:
            resume = " (a partial download goes on where it stopped)" if partial else ""
            print("to download%s: python -m assistant_server.models download" % resume)
        return 1 if missing else 0
    names = args.only or list(MODELS)
    need = sum(remaining(name, config) for name in names)
    free = shutil.disk_usage(config.data if config.data.exists() else Path.cwd()).free
    if need and free < need + 512 * 1024**2:
        print("Not enough disk space: %s needed, %s free" % (size_label(need), size_label(free)))
        return 1
    for name in names:
        print(describe(MODELS[name], config))
        try:
            download(name, config)
        except (OSError, http.client.HTTPException) as error:
            print("  stopped: %s\n  run the same command again: it goes on where it stopped" % error)
            return 1
        except ValueError as error:
            print("  refused: %s (the file was deleted)" % error)
            return 1
        print("  ok: %s" % MODELS[name].folder(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
