# The computer device

An ordinary computer as a voice-assistant device: its microphone and speaker, a wake word
(or a key), echo cancellation in the device, and a simple screen in the browser. It is the
plain `DeviceSession` with three options filled in, and a template for your own devices:

| What the device has | How the session is told |
| --- | --- |
| a wake word (or Enter, or the page's Talk button) | it calls `session.start_turn()` |
| a strong echo canceller, once settled on the room | it sets `session.echo_cancelled = True` |
| a browser page | it is the session's `screen=`, and shows the session's events |

```text
microphone ─► resample to 16 kHz ─► echo canceller ─► wake word ─► DeviceSession.feed
                                         ▲                 │
                                         │ what was played └─► session.start_turn()
speaker ◄── resample to the device rate ◄─┴── playback buffer ◄── play (the session's reply)
screen (http://127.0.0.1:<port>) ◄── state, words heard, reply, the assistant's pages
```

After the trigger the device only streams. It never decides when the request is over: the
session does (its own end of speech and resume).

## What it needs

| Part | Package | Without it |
| --- | --- | --- |
| microphone and speaker | `numpy`, `sounddevice` (brings PortAudio on macOS and Windows; on Linux `apt install libportaudio2`) | it does not start, and says so |
| wake word | `openwakeword`, `onnxruntime` | Enter, or the screen's Talk button, starts a turn |
| strong echo cancellation | `livekit` (WebRTC's AEC3) | a weaker canceller runs (SpeexDSP if the system has `libspeexdsp`, else numpy); use headphones to talk over replies |
| screen | nothing (standard library) | `--no-screen` |
| music | the Spotify app, installed and signed in, and Spotify connected in your Claude account (`docs/services.md`) | a music request is answered with what to connect; with the connector but no app, playing fails |

```bash
pip install -e ".[computer]"
```

The device sends no end-of-speech score, so the session decides alone with the package's
own end of speech, from the CPU models in the data folder.

**Wake word models.** openWakeWord's code is Apache-2.0. Its pretrained models are not part
of this package and have their own licence (its project publishes them under CC BY-NC-SA
4.0, non-commercial use). They are downloaded from the project's releases the first time a
model is used, into the openwakeword package's own folder. The default is `hey_jarvis`;
other pretrained names are `hey_mycroft` and `hey_rhasspy`, or give the path of a model you
trained (`--wake-word path/to/model.onnx`).

## Run it

```bash
python -m assistant_server.examples.computer --list-devices
python -m assistant_server.examples.computer --input 1 --output 2
```

It runs `Assistant()`. To run your own assistant, write a function that returns it and
pass `--assistant my_setup:build`.

The screen opens in the browser. Say the wake word, or press Enter, then speak. `q` and
Enter quit. Options: `--wake-word` (`none` for keys only), `--threshold` (0.5; lower fires
more easily), `--echo auto|webrtc|speex|nlms|off`, `--no-screen`, `--screen-port`,
`--no-browser`.

In your own program:

```python
from assistant_server.examples.computer import wakeword
from assistant_server.examples.computer.audio import SoundDeviceMicrophone, SoundDeviceSpeaker
from assistant_server.examples.computer.device import computer_session
from assistant_server.examples.computer.frontend import DeviceFrontEnd, make_canceller
from assistant_server.examples.computer.screen import Screen

front = DeviceFrontEnd(SoundDeviceMicrophone(), SoundDeviceSpeaker(),
                       wake_word=wakeword.load("hey_jarvis"), echo=make_canceller(), screen=Screen())
session = computer_session(front, assistant)      # any other DeviceSession option goes here too
front.start()
```

## The computer on another machine

The microphone, wake word, echo canceller, speaker and screen can run on one computer (a
laptop) and the assistant on another (the desktop with the GPU).

1. **On the desktop**, make the link file, with the desktop's address on your network
   (192.0.2.10 stands for it; give several to be tried in turn), then run the assistant:

   ```bash
   python -m assistant_server.examples.computer.link prepare 192.0.2.10
   python -m assistant_server.examples.computer.link serve
   ```

   It listens on those addresses only, TCP port 8766 (`prepare --port` for another): let it
   through the desktop's firewall. `serve --assistant my_setup:build` runs your own assistant.

2. **Copy the link file** to the laptop. `prepare` prints where it is (`computer-link/` in the
   data folder):

   ```bash
   scp desktop:assistant-server/build/computer-link/computer-link.json ~/computer-link.json
   ```

   It holds the shared secret and the desktop's certificate: whoever has it can talk to your
   assistant. It is kept readable by you only.

3. **On the laptop**, install the package without the assistant's own (large) dependencies,
   then connect:

   ```bash
   pip install --no-deps -e . && pip install numpy sounddevice openwakeword onnxruntime livekit
   python -m assistant_server.examples.computer.link connect
   ```

   It takes the options above, `--link` for a link file elsewhere, and `--host` for one address
   instead of the file's. It connects again by itself when the network drops.

One laptop is served at a time; a second one that connects takes the place of the first. Music
is not played on the laptop. `prepare` again (other addresses, say) keeps the secret and the
certificate; to shut an old copy out, delete the `computer-link` folder, `prepare`,
copy the file and start `serve` again.

In your own program, beside other devices on the same `Assistant`:

```python
from assistant_server.examples.computer.link.server import ComputerLink

link = ComputerLink(assistant, others_first=True).start()
```

`others_first=True` lets the other devices win: the laptop starts nothing while one of them has
a turn open (its screen says busy), and its own turn stops when one of them starts. Without it
(the default) the last device to start a turn has the recogniser. Any other keyword goes to the
laptop's `DeviceSession`.

## How it is built

- **`frontend.DeviceFrontEnd`**: the parts that touch the computer, with nothing about turns
  in them: microphone, resampler, echo canceller, wake word, playback buffer, speaker,
  screen. Its calls (`play`, `stop_play`, `show`) and callbacks (`on_audio`, `on_trigger`,
  `on_tap`, `on_echo`) are all the session needs, so they can also be carried over a
  network connection to a front end on another computer (`link`).
- **`device.computer_session`**: the `DeviceSession` on a front end: `play` and `stop` go to
  its playback buffer, the wake word to `start_turn`, the canceller's status to
  `echo_cancelled`, and `ScreenView` turns the session's events into what the page shows,
  sending only what changed.
- **`echo_cancel`**: the echo canceller (WebRTC's AEC3, SpeexDSP or numpy), with the
  speaker-to-microphone delay estimated from the audio.
- **`audio`**: sounddevice microphone and speaker opened at their own rate, the playback
  buffer, and a WAV-file microphone and a null speaker for tests.
- **music**: run on this computer (`run.run_local`), the session declares `music.play_uri`
  (`assistant_server.services.music`) and carries it out by opening the `spotify:` uri with
  the system's opener (`xdg-open`, `open`), which hands it to the Spotify app
  (`services.music.play_on_this_computer`). `computer_session` alone declares no actions:
  give it `actions=[PLAY_ACTION], perform=play_on_this_computer` (or your own) in your program.
- **`screen`**: the web page (`screen.html`), served on 127.0.0.1 only; every request
  carries a token made for the run.
- **`link`**: the computer on another machine. `link.client` carries a `DeviceFrontEnd`'s calls
  to the desktop, `link.server.RemoteFrontEnd` stands for it there, and `link.wire` is what goes
  between them: one TLS connection to the certificate in the link file, opened with a proof of
  the shared secret.

## Cancelling the echo, and barge-in

The device hears its own replies. With WebRTC's canceller (`livekit` installed) it removes
them from the microphone, and once the canceller has heard about 2.5 s of reply and settled
on the room (the screen says "settled") the session is told `echo_cancelled`: it listens
over its replies, and you can talk over one to interrupt it. The delay between speaker and
microphone is measured from the first reply.

With a weaker canceller, or `--echo off`, the session is never told `echo_cancelled`. It
then hears silence while a reply may be audible: nothing said over a reply interrupts it;
the wake word, Enter or Talk does. The window after a reply (a few seconds to go on without
the wake word) works either way. With headphones, `--echo off` is right.

The screen's footer shows the canceller in use, whether it has settled, and the measured
delay.

## The screen

States: idle, listening, thinking, speaking, busy (a turn was refused, for example while
another device talks: the session's `gate=`) and not connected. Below them, the words heard
as they arrive (grey until final) and the reply. The assistant's pages open beside them in
a sandboxed frame without network access, and touches on them go back to the assistant.

## Tests

`tests/test_computer_device.py` (fake audio devices, synthetic audio, whole turns with
scripted stand-ins), `tests/test_computer_echo_cancel.py` and `tests/test_computer_link.py`
(the two machines, both on loopback).
