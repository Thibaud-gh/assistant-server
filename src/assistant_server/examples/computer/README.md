# The computer device

An ordinary computer as a voice-assistant device: its microphone and speaker, a wake word
(or a key), echo cancellation in the device, and a simple screen in the browser. It is a
complete `Device` for a `DeviceSession`, and a template for your own devices.

```text
microphone ─► resample to 16 kHz ─► echo canceller ─► wake word ─► DeviceSession.feed
                                         ▲                 │
                                         │ what was played └─► start a turn
speaker ◄── resample to the device rate ◄─┴── playback buffer ◄── the session's reply
screen (http://127.0.0.1:<port>) ◄── state, words heard, reply, the assistant's screens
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

```bash
pip install numpy sounddevice openwakeword onnxruntime livekit
```

The device sends no end-of-speech score, so the session decides alone with the package's
own endpoint: it needs the CPU turn models and the streaming end-of-turn model in the data
folder (`Config.turn_models`, `Config.streaming_turn`; `streaming_turn.download()` fetches
the latter).

**Wake word models.** openWakeWord's code is Apache-2.0. Its pretrained models are not part
of this package and have their own licence (its project publishes them under CC BY-NC-SA
4.0, non-commercial use). They are downloaded from the project's releases the first time a
model is used, into the openwakeword package's own folder. The default is `hey_jarvis`;
other pretrained names are `hey_mycroft` and `hey_rhasspy`, or give the path of a model you
trained (`--wake-word path/to/model.onnx`).

## Run it on one computer

The device runs in the same process as your assistant. Write a function that returns the
`DeviceSession`'s keyword arguments, the same objects as in the package's quick start:

```python
# my_setup.py
from assistant_server import Assistant, config
from assistant_server.rules import QuickRules

def build():
    assistant = Assistant.from_config(config.current(), QuickRules(my_planner), tts=my_voice)
    return {"assistant": assistant, "asr": my_recogniser}
```

```bash
python -m assistant_server.examples.computer --list-devices
python -m assistant_server.examples.computer --assistant my_setup:build --input 1 --output 2
```

The screen opens in the browser. Say the wake word, or press Enter, then speak. `q` and
Enter quit. Options: `--wake-word` (`none` for keys only), `--threshold` (0.5; lower fires
more easily), `--echo auto|webrtc|speex|nlms|off`, `--no-screen`, `--screen-port`,
`--no-browser`.

In your own program:

```python
from assistant_server.examples.computer import wakeword
from assistant_server.examples.computer.audio import SoundDeviceMicrophone, SoundDeviceSpeaker
from assistant_server.examples.computer.device import ComputerDevice, ComputerSession
from assistant_server.examples.computer.frontend import DeviceFrontEnd, make_canceller
from assistant_server.examples.computer.screen import Screen

front = DeviceFrontEnd(SoundDeviceMicrophone(), SoundDeviceSpeaker(),
                       wake_word=wakeword.load("hey_jarvis"), echo=make_canceller(), screen=Screen())
device = ComputerDevice(front)
session = ComputerSession(device, log, assistant=assistant, asr=recogniser)
device.attach(session)
front.start()
```

## How it is built

- **`frontend.DeviceFrontEnd`**: the parts that touch the computer, with nothing about turns
  in them: microphone, resampler, echo canceller, wake word, playback buffer, speaker,
  screen. Its calls (`play`, `end_play`, `stop_play`, `show`) and callbacks (`on_audio`,
  `on_trigger`, `on_drained`, `on_tap`) are all a device's logic needs, so they can also be
  carried over a network connection to a front end on another computer.
- **`device.ComputerDevice`**: the `Device` callbacks of the session, carried out on a
  front end. It is the reference device (`assistant_server.devices.LocalDevice`) with a real
  speaker: what LocalDevice does when a reply has been sent, this device does when the
  front end reports it played to the end. It keeps the screen up to date.
- **`device.ComputerSession`**: a `DeviceSession` that shows the assistant's screens (skill
  pages, pictures) and sends touches on them back to the skill store.
- **`echo_cancel`**: the echo canceller (WebRTC's AEC3, SpeexDSP or numpy), with the
  speaker-to-microphone delay estimated from the audio.
- **`audio`**: sounddevice microphone and speaker opened at their own rate, a resampler,
  the playback buffer, and a WAV-file microphone and a null speaker for tests.
- **`screen`**: the web page (`screen.html`), served on 127.0.0.1 only; every request
  carries a token made for the run.

## Cancelling the echo, and barge-in

The device hears its own replies. With WebRTC's canceller (`livekit` installed) it
removes them from the microphone and declares `Capabilities.echo_cancellation=True`: the
session listens over its replies, and you can talk over one to interrupt it, once the
canceller has heard about 2.5 s of reply and settled on the room (the screen says
"settled"; until then `ComputerSession.barge_in_allowed()` is False). The delay between
speaker and microphone is measured from the first reply.

With a weaker canceller, or `--echo off`, the device declares no echo cancellation. The
session then feeds silence while a reply may be audible, and the device also silences its
microphone until the reply has really played. Nothing said over a reply interrupts it;
the wake word, Enter or Talk does. The window after a reply (a few seconds to go on
without the wake word) works either way. With headphones, `--echo off` is right.

The screen's footer shows the canceller in use, whether it has settled, and the measured
delay.

## The screen

States: idle, listening, thinking, speaking, busy (the integration refused a turn, for
example while another device talks) and not connected. Below them, the words heard as
they arrive (grey until final) and the reply. The assistant's screens open beside them in a
sandboxed frame without network access, and touches on them go back to the assistant.

## Tests

`tests/test_computer_device.py` (fake audio devices, synthetic audio, whole turns with
scripted stand-ins) and `tests/test_computer_echo_cancel.py`.
