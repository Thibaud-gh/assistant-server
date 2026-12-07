# assistant-server

A voice-assistant server that runs on a desktop for any device with a microphone and a
speaker. The device streams 16 kHz microphone audio once a turn starts (a wake word, or a
button pressed once); the server decides when the request is over and whether the speaker
went on, recognises the words and who said them, answers simple requests with rules and
everything else with a planner (the Claude command-line tool), and streams the reply back
for the device to play. Memories, preferences and voice-built skills are kept in a local
data folder.

It runs a real home assistant every day, but as a library it is early: see
[Status and limits](#status-and-limits) before you build on it. The API will change.

## Requirements

- Linux, Python 3.10 or newer.
- **An NVIDIA GPU** (about 12 GB) for the speech recognisers: Qwen3-ASR 1.7B, and
  Nemotron streaming 0.6B as an optional second hearing. A voice (text to speech) also
  wants the GPU; none ships yet (see below).
- **The `claude` command-line tool**, signed in with your own Claude subscription
  (`claude`, then follow the login). The planner runs it headless (`claude -p`) in a folder
  outside your projects. Follow Anthropic's terms for your account.
- For skills' own actions: `bubblewrap` (`bwrap`) and `/usr/bin/python3`; each action runs
  in a fresh sandbox with no network, no home and no project.

The CPU models (speech detector, end of turn, speaker) run anywhere.

## Install

```bash
git clone <this repository> assistant-server && cd assistant-server
pip install -e ".[asr,endpoint,speaker]"
```

| Extra | For | Packages |
| --- | --- | --- |
| (none) | the engine, rules, planner, stores | numpy, scipy, jsonschema |
| `asr` | speech recognition on the GPU | torch, transformers, accelerate |
| `endpoint` | the session's own end of speech and resume | onnxruntime, transformers, torch, torchaudio, huggingface_hub, ten-vad |
| `speaker` | naming speakers, enrolling voices | `endpoint` plus soundfile |
| `audio` | the reference device on this computer's sound card | sounddevice |
| `computer` | the computer-device example | sounddevice, openwakeword, onnxruntime, livekit |
| `dashboard` | the dashboard's video replays | soundfile |
| `test` | the tests | soundfile |

## Models

Models are never part of this package; each keeps its publisher's terms. Everything goes
into the data folder (`ASSISTANT_SERVER_DATA`, else `build/` in the working directory):

| Model | Where | How to get it today |
| --- | --- | --- |
| streaming end of turn | `desktop-endpoint/models/streaming-turn` | `python -c "from assistant_server import streaming_turn; streaming_turn.download()"` |
| Silero VAD, WeSpeaker ResNet34, smart-turn v3.2 | `desktop-endpoint/models` | by hand: the pinned URLs and hashes are in `assistant_server/turn_model_assets.py` |
| TEN VAD (the default speech detector) | `pip install ten-vad` (in `endpoint`), or a runtime folder in `vad-eval` (`ASSISTANT_SERVER_TEN_VAD_DIR`) | `ASSISTANT_SERVER_VAD=silero` uses Silero instead, which needs only onnxruntime |
| Qwen3-ASR 1.7B, Nemotron streaming | `asr/models/qwen`, `asr/models/nemotron` (with a `download-manifest.json`) | by hand from their publishers |

*Not built yet:* a single `python -m assistant_server.models download` command.

## Quick start: the computer device

`assistant_server.examples.computer` turns this computer into a device: microphone and
speaker, a wake word (openWakeWord, `hey_jarvis` by default) or the Enter key, echo
cancellation, and a status page in the browser. It needs your assistant, built by a
function you write:

```python
# my_setup.py
from assistant_server import Assistant, config
from assistant_server.asr_compare import Comparison
from assistant_server.planner.claude_cli import ClaudeCLIPlanner
from assistant_server.rules import QuickRules

def log(event, **fields):
    print(event, fields)

def build():
    assistant = Assistant.from_config(config.current(), QuickRules(ClaudeCLIPlanner(log=log)), tts=my_voice)
    return {"assistant": assistant, "asr": Comparison.load(log, names=("qwen",), primary="qwen")}
```

```bash
pip install -e ".[asr,endpoint,computer]"
python -m assistant_server.examples.computer --list-devices
python -m assistant_server.examples.computer --assistant my_setup:build --input 1 --output 2
```

`my_voice` is yours to supply (see `assistant_server/tts.py`: `chunks(text, cancel, ...)`
yields int16 16 kHz arrays); without a voice there is nothing to hear.
`src/assistant_server/examples/computer/README.md` has the details, and
`tests/test_public_assistant.py` runs a whole conversation with stand-ins
(`assistant_server.testing`).

## The device protocol, in brief

One `Assistant` per install; one `DeviceSession` per device connection
(`assistant_server.session`). The device:

- starts a turn (`Trigger.WAKE_WORD` or `Trigger.BUTTON`) and feeds microphone audio,
  int16 mono 16 kHz, from then on;
- declares what it can do in `Capabilities` (echo cancellation, pausing playback, a
  continuous capture stream, an optional end-of-speech score of its own and its weight);
- implements the `Device` callbacks: play the reply's frames, close or reopen the
  microphone, show transcripts and progress, end the turn.

The session, not the device, decides when the request is done. A device's own detector
is at most one more signal. Without echo cancellation the session never listens over its
own voice; only a new trigger interrupts a reply. `devices.LocalDevice` (sound card) and
`devices.FileDevice` (a WAV file) are complete reference devices. This surface is being
simplified; expect it to change.

## Dashboard

```bash
python -m assistant_server.dashboard --port 8780      # http://127.0.0.1:8780/
```

A live map of each request (listening, pauses and resumes, planners, the reply), read
from the event log and turn records in the data folder; `/?history=FROM/TO` replays a past
stretch. See `src/assistant_server/dashboard/README.md`.

## Voice enrolment

```bash
python -m assistant_server.enrol "Sam" clip1.wav clip2.wav clip3.wav
python -m assistant_server.enrol "Sam" --record 6      # guided, needs the `audio` extra
```

At least three clips of one person speaking. The signature is saved with the name in the
data folder's people file, which the pipeline reads to name the speaker of each request.

## Status and limits

- **No voice ships.** `tts.TTS` is a protocol; the backend used in production (Breeze
  TTS 2 with a reference clip) is not in this package yet.
- **No model download command**, and no single command that runs a whole assistant:
  you assemble it (see the quick start).
- **Only the Claude CLI planner** is included; it needs a Claude subscription login.
- **The API is not stable.** `DeviceSession`'s constructor, the `Device` protocol and the
  quick start are being reshaped toward a simple default case; some names still carry
  their history (the data folder's layout, `window.Echo` in skill pages,
  `CustomSkillStore`).
- Tuned and tested in English, with one kind of smart speaker and a laptop; the end of
  speech defaults were fitted on recorded requests from a device with hardware echo
  cancellation.
- Linux with CUDA is the only tested platform for the recognisers.

## Tests

```bash
pip install -e ".[test]"
python -m unittest discover -s tests
```

They need no model and no GPU: tests that need the real models skip when those are not in
the data folder.

## Licence and privacy

MIT (`LICENSE`). Audio, transcripts, voice profiles and memories stay in the data folder
on your desktop; only the planner's request text and its context go to the Claude CLI,
and only for requests the rules cannot answer.
