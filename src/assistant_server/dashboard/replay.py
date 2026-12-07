"""Replay a past stretch of the pipeline as a video: the lines page frame by frame, with what
the device's microphone heard at the same moments. Optional: needs Firefox and ffmpeg.

    python -m assistant_server.dashboard.replay FROM TO OUT.mp4 [--port 8780] [--fps 15]

FROM/TO: epoch seconds or ISO UTC times. The dashboard server must be running on --port
(python -m assistant_server.dashboard), reading the same data folder as this command.

Firefox (driven through Marionette) and ffmpeg are found on PATH, or given with --firefox and
--ffmpeg (or ASSISTANT_DASHBOARD_FIREFOX, ASSISTANT_DASHBOARD_FFMPEG). Neither is bundled.
numpy and soundfile write the soundtrack.

Sound: each turn's recording (its turn record's audio file, then its monitor file, which goes
on while the reply plays) placed at the turn's start. The reply's own voice is not in the
recordings when the device cancels it from its microphone, so replies are only on screen. The
uplink is usually quiet: it is raised to speech level with a soft limiter for the loud moments.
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
from .server import Sources, history, when

RATE = 16000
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


def soundtrack(sources, start, end, out):
    """The microphone, as heard at each moment between start and end, to a WAV file."""
    import numpy as np
    import soundfile as sf

    data = history(sources, start, end)
    track = np.zeros(int((end - start) * RATE) + RATE, dtype=np.float64)
    placed = []
    for record in data["turns"]:
        folder = sources.turns / record["session"]
        info = json.loads((folder / "session.json").read_text())
        at = info.get("created_at") or record["t"]
        pieces = [folder / (info.get("audio_file") or "audio.wav")]
        if info.get("monitor_audio_file"):
            pieces.append(folder / info["monitor_audio_file"])
        audio = [sf.read(p, dtype="float64")[0] for p in pieces if p.exists()]
        audio = np.concatenate([a.mean(axis=1) if a.ndim > 1 else a for a in audio] or [np.zeros(0)])
        offset = int(round((at - start) * RATE))
        a, b = max(0, offset), min(len(track), offset + len(audio))
        if b > a:
            track[a:b] += audio[a - offset : b - offset]
            placed.append((record["session"][:8], round(at - start, 2), round(len(audio) / RATE, 2)))
    # Speech level: the louder half-seconds set the gain; a soft limiter keeps bangs in check.
    blocks = [track[i : i + RATE // 2] for i in range(0, len(track), RATE // 2)]
    levels = sorted(float(np.sqrt(np.mean(x**2))) for x in blocks if len(x) and np.any(x))
    speech = levels[int(len(levels) * 0.8)] if levels else 0.0
    gain = min(400.0, 0.08 / speech) if speech > 0 else 1.0
    track = np.tanh(track * gain * 1.2) / 1.2
    sf.write(str(out), track[: int((end - start) * RATE)].astype(np.float32), RATE)
    return placed, gain


def frames(start, end, fps, port, out, firefox, ffmpeg, root, query=""):
    """The page at every frame, to a silent H.264 file; the number of frames."""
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
    args = parser.parse_args(argv)
    firefox, ffmpeg = program("firefox", args.firefox), program("ffmpeg", args.ffmpeg)
    sources = Sources.from_config(Config(args.data) if args.data else current())
    start, end = when(args.start), when(args.end)
    root = work_root(firefox, args.work)
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=root))
    try:
        placed, gain = soundtrack(sources, start, end, work / "mic.wav")
        n = frames(start, end, args.fps, args.port, work / "video.mp4", firefox, ffmpeg, root, args.query)
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(work / "video.mp4"), "-i", str(work / "mic.wav")]
            + ["-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(args.out.resolve())],
            check=True,
        )
        print(json.dumps({"out": str(args.out), "frames": n, "turns": placed, "gain": round(gain, 1)}))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
