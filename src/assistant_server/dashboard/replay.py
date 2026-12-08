"""Replay a past stretch of the pipeline as a video: the lines page frame by frame, with the
people and the assistant heard at the same moments. Optional: needs Firefox and ffmpeg.

    python -m assistant_server.dashboard.replay FROM TO OUT.mp4 [--port 8780] [--fps 15]
        [--alias "Name=Other name"]... [--voices FOLDER]

FROM/TO: epoch seconds or ISO UTC times. The dashboard server must be running on --port
(python -m assistant_server.dashboard), reading the same data folder as this command.

Firefox (driven through Marionette) and ffmpeg are found on PATH, or given with --firefox and
--ffmpeg (or ASSISTANT_DASHBOARD_FIREFOX, ASSISTANT_DASHBOARD_FFMPEG). Neither is bundled.
numpy and soundfile write the soundtrack.

Sound (soundtrack): each turn's microphone recording placed at the turn's start, and the
assistant's reply where the device played it: as recorded with the turn, else said again
from its words (--voices: a folder made with assistant_server.dashboard.voices, marked as
such on screen and in the file's metadata), else silent.

--alias "Name=Other name" shows Other name wherever the page would show Name (transcripts,
replies, labels); it cannot change what is heard.
"""

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from ..config import Config, current
from . import voices as voice_audio
from .server import Sources, history, when

RATE = 16000
FRAME = 320  # 20 ms
# While the assistant speaks: microphone windows this far under speech level are its echo.
DUCK_BELOW = 15
DUCK_DB = 18
WIDTH, HEIGHT = 1080, 675


def program(name, given=None):
    """The path of Firefox or ffmpeg: as given, else from the environment, else on PATH."""
    found = given or os.environ.get(f"ASSISTANT_DASHBOARD_{name.upper()}") or shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found: install it, or pass --{name} PATH")
    return found


def work_root(firefox, given=None):
    """Where the temporary Firefox profile goes. A snap Firefox reads only non-hidden folders
    of the home folder, not /tmp."""
    if given:
        return Path(given)
    if snap(firefox):
        return Path.home() / "assistant-dashboard-render"
    return Path(tempfile.gettempdir())


def snap(path):
    """Whether a program is a snap: under /snap, or a wrapper script that starts one."""
    real = os.path.realpath(path)
    if "/snap/" in real:
        return True
    try:
        with open(real, "rb") as f:
            return b"/snap/bin/" in f.read(4096)
    except OSError:
        return False


class Marionette:
    """A minimal client of Firefox's remote protocol."""

    def __init__(self, port):
        for _ in range(100):
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("Firefox's Marionette port did not open")
        self.buf = b""
        self.read()  # handshake
        self.id = 0
        self.call("WebDriver:NewSession", {"capabilities": {}})

    def read(self):
        while b":" not in self.buf:
            self.buf += self.sock.recv(65536)
        size, _, rest = self.buf.partition(b":")
        size = int(size)
        while len(rest) < size:
            rest += self.sock.recv(1 << 20)
        self.buf = rest[size:]
        return json.loads(rest[:size])

    def call(self, name, params):
        self.id += 1
        msg = json.dumps([0, self.id, name, params]).encode()
        self.sock.sendall(str(len(msg)).encode() + b":" + msg)
        while True:
            reply = self.read()
            if reply[1] == self.id:
                if reply[2]:
                    raise RuntimeError(f"{name}: {reply[2]}")
                return reply[3]

    def script(self, text):
        return self.call("WebDriver:ExecuteScript", {"script": text, "args": []})["value"]


def soundtrack(sources, start, end, out, voices=None):
    """The people and the assistant, as heard at each moment between start and end, to a
    WAV file; what was placed, and whether replies said again were used.

    People: each turn's microphone recording (its audio file, then its monitor file, which
    goes on while the reply plays) placed at the turn's start. Assistant: each turn's reply
    as recorded (voices.recorded), else, with `voices` (a folder with replies.json and its
    WAV files), the reply said again (voices.resynthesised). Each is raised to speech
    level on its own. While the assistant speaks, the microphone's quiet parts (what is
    left of the reply's echo after the device cancelled it) are lowered, so the reply is
    not heard twice; speech over the reply is louder and stays."""
    import numpy as np
    import soundfile as sf

    data = history(sources, start, end)
    size = int((end - start) * RATE) + RATE
    people, assistant = np.zeros(size), np.zeros(size)
    placed = []
    said_again = {}
    if voices is not None:
        listed = json.loads((Path(voices) / "replies.json").read_text())
        for reply in listed["replies"]:
            if "wav" in reply and (Path(voices) / reply["wav"]).exists():
                said_again.setdefault(reply["session"], []).append(reply)

    def add(track, at, audio):
        offset = int(round((at - start) * RATE))
        a, b = max(0, offset), min(len(track), offset + len(audio))
        if b > a:
            track[a:b] += audio[a - offset : b - offset]

    resynthesised = 0
    for record in data["turns"]:
        folder = sources.turns / record["session"]
        info = json.loads((folder / "session.json").read_text())
        at = info.get("created_at") or record["t"]
        pieces = [folder / (info.get("audio_file") or "audio.wav")]
        if info.get("monitor_audio_file"):
            pieces.append(folder / info["monitor_audio_file"])
        audio = [sf.read(p, dtype="float64")[0] for p in pieces if p.exists()]
        audio = np.concatenate([a.mean(axis=1) if a.ndim > 1 else a for a in audio] or [np.zeros(0)])
        add(people, at, audio)
        reply = voice_audio.recorded(folder, info)
        kind = "recorded" if reply else None
        if not reply:
            for again in said_again.get(record["session"], []):
                reply += voice_audio.resynthesised(again, voice_audio.read_pcm(Path(voices) / again["wav"]))
                kind = "resynthesised"
            resynthesised += kind == "resynthesised"
        for plays, samples in reply:
            add(assistant, plays, samples)
        placed.append((record["session"][:8], round(at - start, 2), round(len(audio) / RATE, 2), kind))
    speaking = speaking_mask(assistant)

    # Speech level: the louder half-seconds set each track's gain (the microphone's outside
    # the replies); a soft limiter keeps bangs in check.
    def gain(track, where):
        blocks = [track[i : i + RATE // 2] for i in range(0, len(track), RATE // 2)]
        levels = sorted(
            float(np.sqrt(np.mean(x**2))) for i, x in enumerate(blocks) if where[i] and len(x) and np.any(x)
        )
        speech = levels[int(len(levels) * 0.8)] if levels else 0.0
        return min(400.0, 0.08 / speech) if speech > 0 else 1.0

    halves = len(range(0, size, RATE // 2))
    quiet = [not speaking[i * RATE // 2 : (i + 1) * RATE // 2].any() for i in range(halves)]
    mic_gain = gain(people, quiet if any(quiet) else [True] * halves)
    people *= mic_gain * duck(people * mic_gain, speaking)
    assistant *= gain(assistant, [True] * halves)
    track = np.tanh((people + assistant) * 1.2) / 1.2
    sf.write(str(out), track[: int((end - start) * RATE)].astype(np.float32), RATE)
    return placed, mic_gain, resynthesised


def level(track):
    """Each sample's level: the RMS of its 20 ms window."""
    import numpy as np

    pad = (-len(track)) % FRAME
    rms = np.sqrt(np.mean(np.pad(track, (0, pad)).reshape(-1, FRAME) ** 2, axis=1))
    return np.repeat(rms, FRAME)[: len(track)]


def speaking_mask(assistant):
    """Where the assistant is heard: its sound, and the 0.3 s after (the room's echo of it)."""
    import numpy as np

    return trailing_mean(level(assistant) > 1e-4, int(0.3 * RATE)) > 0


def duck(people, speaking):
    """The microphone's gain while the assistant speaks: its 20 ms windows quieter than
    speech (0.08 RMS) by more than DUCK_BELOW dB are lowered by DUCK_DB dB, smoothly; 1
    elsewhere."""
    import numpy as np

    loud = level(people) > 0.08 * 10 ** (-DUCK_BELOW / 20)
    target = np.where(speaking & ~loud, 10 ** (-DUCK_DB / 20), 1.0)
    return trailing_mean(target, FRAME * 2)  # 40 ms


def trailing_mean(x, n):
    """The mean of each sample's n last samples (fewer at the start)."""
    import numpy as np

    total = np.cumsum(np.asarray(x, dtype=np.float64))
    before = np.concatenate([np.zeros(n), total[:-n]]) if len(total) > n else np.zeros(len(total))
    count = np.minimum(np.arange(1, len(total) + 1), n)
    return (total - before) / count


def frames(start, end, fps, port, out, firefox, ffmpeg, root, query="", aliases=None, caption=None):
    """The page at every frame, to a silent H.264 file; the number of frames. `aliases`
    ({name: shown instead}) and `caption` (a line in a corner) are given to the page."""
    root.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(dir=root))
    with socket.socket() as probe:  # a free port, so runs never meet a Firefox still quitting
        probe.bind(("127.0.0.1", 0))
        mport = probe.getsockname()[1]
    (profile / "user.js").write_text(
        f'user_pref("marionette.port", {mport});\nuser_pref("layout.css.devPixelsPerPx", "1.0");\n'
    )
    browser = subprocess.Popen(
        [firefox, "--headless", "--marionette", "--no-remote", "--profile", str(profile)]
        + [f"--window-size={WIDTH},{HEIGHT}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    m = encoder = None
    try:
        m = Marionette(mport)
        m.call("WebDriver:SetWindowRect", {"width": WIDTH, "height": HEIGHT})
        url = f"http://127.0.0.1:{port}/?history={start}/{end}&frames=1" + (f"&{query}" if query else "")
        m.call("WebDriver:Navigate", {"url": url})
        for _ in range(200):
            if m.script("return !!window.dashReady"):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("the page did not load its data: is the dashboard server running on --port?")
        if aliases:
            m.script(f"return window.dashAlias({json.dumps(aliases)})")
        if caption:
            m.script(f"return window.dashCaption({json.dumps(caption)})")
        height = HEIGHT
        for _ in range(4):  # make the viewport itself WIDTH x HEIGHT
            inner = m.script("return innerHeight")
            if inner == HEIGHT:
                break
            height += HEIGHT - inner
            m.call("WebDriver:SetWindowRect", {"width": WIDTH, "height": height})
            time.sleep(0.2)
        encoder = subprocess.Popen(
            [ffmpeg, "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-i", "-"]
            + ["-vf", f"scale={WIDTH}:{HEIGHT + HEIGHT % 2},setsar=1,format=yuv420p"]
            + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out)],
            stdin=subprocess.PIPE,
        )
        n = int((end - start) * fps)
        for i in range(n):
            m.script(f"return window.renderAt({i / fps:.4f})")
            png = m.call("WebDriver:TakeScreenshot", {"full": False})["value"]
            encoder.stdin.write(base64.b64decode(png))
        encoder.stdin.close()
        encoder.wait()
        return n
    finally:
        try:  # a snap Firefox cannot be signalled from here: ask it to quit
            m.call("Marionette:Quit", {"flags": ["eForceQuit"]})
        except Exception:
            pass
        try:
            browser.wait(15)
        except subprocess.TimeoutExpired:
            pass
        shutil.rmtree(profile, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m assistant_server.dashboard.replay",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("start", help="epoch seconds or ISO UTC time")
    parser.add_argument("end", help="epoch seconds or ISO UTC time")
    parser.add_argument("out", type=Path, help="the video to write (.mp4)")
    parser.add_argument("--port", type=int, default=8780, help="the running dashboard server's port")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--data", type=Path, help="the data folder (default: ASSISTANT_SERVER_DATA, else ./build)"
    )
    parser.add_argument("--firefox", help="Firefox's path (default: on PATH)")
    parser.add_argument("--ffmpeg", help="ffmpeg's path (default: on PATH)")
    parser.add_argument("--work", help="a folder for temporary files (a snap Firefox needs one in your home)")
    parser.add_argument("--query", default="", help="more page options, e.g. join=30 or wake=Computer")
    parser.add_argument(
        "--alias",
        action="append",
        default=[],
        metavar="NAME=SHOWN",
        help="show SHOWN instead of NAME on the page (repeat for more names)",
    )
    parser.add_argument(
        "--voices",
        type=Path,
        help="a folder of replies said again (assistant_server.dashboard.voices) for turns recorded without",
    )
    args = parser.parse_args(argv)
    aliases = parse_aliases(parser, args.alias)
    firefox, ffmpeg = program("firefox", args.firefox), program("ffmpeg", args.ffmpeg)
    sources = Sources.from_config(Config(args.data) if args.data else current())
    start, end = when(args.start), when(args.end)
    root = work_root(firefox, args.work)
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=root))
    try:
        placed, gain, again = soundtrack(sources, start, end, work / "sound.wav", args.voices)
        caption = RESYNTHESISED if again else None
        n = frames(
            start,
            end,
            args.fps,
            args.port,
            work / "video.mp4",
            firefox,
            ffmpeg,
            root,
            args.query,
            aliases,
            caption,
        )
        note = ["-metadata", f"comment={caption}"] if caption else []
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(work / "video.mp4"), "-i", str(work / "sound.wav")]
            + ["-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest"]
            + note
            + [str(args.out.resolve())],
            check=True,
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "frames": n,
                    "turns": placed,
                    "gain": round(gain, 1),
                    "resynthesised": again,
                }
            )
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


# On screen and in the file's metadata when a reply is not the recorded voice.
RESYNTHESISED = "Assistant voice re-synthesised from the reply text (not the recorded audio)"


def parse_aliases(parser, given):
    """{name: shown} from NAME=SHOWN options."""
    aliases = {}
    for text in given:
        name, sep, shown = text.partition("=")
        if not sep or not name.strip() or not shown.strip():
            parser.error(f"--alias needs NAME=SHOWN, not {text!r}")
        aliases[name.strip()] = shown.strip()
    return aliases


if __name__ == "__main__":
    sys.exit(main())
