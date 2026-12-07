# assistant-server

A voice assistant that runs on your desktop for any device with a microphone and a
speaker. A turn starts on the device (a wake word, or a button pressed once); from then on
the device streams 16 kHz microphone audio and the server does the rest: it decides when
the request is over and whether you went on, recognises the words, answers simple requests
with rules and everything else with a planner (the Claude command-line tool), speaks the
reply, and listens a few seconds for a follow-up. Memories, preferences and skills built by
voice are kept in a local data folder.

It runs a real home assistant every day, but as a library it is young: read
[Status and limits](#status-and-limits) first.

## Requirements

- Linux and Python 3.10 or newer.
- An NVIDIA GPU with CUDA for the default speech recogniser (Qwen3-ASR 1.7B, 4 GB of
  weights). It is tested on a 12 GB card, which also holds the optional second hearing
  (Nemotron streaming, 2.5 GB of weights).
- The `claude` command (Claude Code), signed in with your own Claude account:
  `claude auth login`. The planner runs it headless, in a folder outside your projects.
  Its use follows your account's terms.
- For the actions of skills built by voice: `bubblewrap` (`bwrap`) and `/usr/bin/python3`.
  Each action runs in a fresh sandbox with no network, no home folder and no project.

- For this computer's microphone and speakers (the `audio` extra): PortAudio
  (`apt install libportaudio2` on Debian and Ubuntu).
- For the default speech detector, TEN VAD: the system's libc++ (`apt install libc++1`).
  Without it, set `ASSISTANT_SERVER_VAD=silero`.

The voice, the speech detector and the end-of-turn models run on the CPU.

## Install

```bash
git clone <this repository> assistant-server && cd assistant-server
pip install -e ".[asr,endpoint,voice,audio]"
```

| Extra | For | Packages |
| --- | --- | --- |
| (none) | the engine, rules, planner, stores | numpy, scipy, jsonschema |
| `asr` | the default recogniser (GPU) | torch, transformers, accelerate |
| `endpoint` | the session's own end of speech and resume (CPU) | onnxruntime, transformers, torch, torchaudio, ten-vad |
| `voice` | the default voice (CPU) | pocket-tts |
| `audio` | this computer's microphone and speakers | sounddevice |
| `speaker` | naming speakers, enrolling voices | `endpoint` plus soundfile |
| `computer` | the computer example (wake word, echo cancellation) | sounddevice, openwakeword, onnxruntime, livekit |
| `dashboard` | the dashboard's video replays | soundfile |
| `test` | the tests | soundfile |

## Download the models

No model is part of this package. One command fetches each from its publisher, at a pinned
revision, checks every file's size and SHA-256, and prints each model's licence and source:

```bash
python -m assistant_server.models download       # the default set, about 4.4 GB
python -m assistant_server.models status         # what is there; --verify hashes every file
python -m assistant_server.models download --only nemotron   # the optional second hearing
python -m assistant_server.models list           # every model, its licence and source
```

The default speech detector, TEN VAD, comes with the `ten-vad` package instead and needs
the system's libc++ (`apt install libc++1` on Debian and Ubuntu); `status` says whether it
loads. Without it, set `ASSISTANT_SERVER_VAD=silero` to use the downloaded Silero VAD.

## Quick start

```bash
python -m assistant_server        # Enter, then speak; q then Enter quits
```

That is the whole assistant on this computer's microphone and speakers. The same in your
own code:

```python
import sounddevice as sd
from assistant_server import Assistant, DeviceSession

assistant = Assistant().prepare()       # every default; prepare() loads them now
speaker = sd.OutputStream(samplerate=16000, channels=1, dtype="int16")
speaker.start()
session = DeviceSession(assistant, play=lambda pcm: speaker.write(pcm.reshape(-1, 1)))
with sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=320,
                    callback=lambda data, *_: session.feed(data[:, 0])):
    while input("Enter to talk, q to quit: ") != "q":
        session.start_turn()
```

Without echo cancellation the assistant does not listen while it speaks: only a new turn
interrupts a reply. Use headphones, or see the computer example below.

## Replace a default

`Assistant()` builds each part the first time it is used. Each is one keyword:

```python
Assistant(
    planner=...,   # ask(text, state, cancel, progress=, effort=, timeout=) -> (plan, metrics)
    rules=[...],   # the rules tried before the planner (default: default_rules())
    asr=...,       # the recogniser the sessions share (begin(turn, publish, complete))
    tts=...,       # the voice: chunks(text, cancel, ...) yields int16 audio at 16 kHz
    memory=...,    # memories and preferences (False: none)
    skills=...,    # the saved skills
    config=...,    # the data folder (assistant_server.config.Config)
    log=...,       # log(event, **fields)
)
```

- **Planner.** The default is `planner.claude_cli.ClaudeCLIPlanner` (Sonnet, medium
  effort). Any object with `ask` will do; the optional hooks (`listening`, `idle`,
  `committed`, `invalidate`, `close`) are in the class docstring of `Assistant`.
- **Rules.** One list in front of the planner. An answer rule subclasses
  `assistant_server.Rule` (`matches(text, state)`, `answer(text, state, cancel, progress)`);
  a command rule is any object with `classify(text, state) -> Decision` for device
  commands said in full. The built-in rules answer thanks, "say that again" and the time:

  ```python
  from assistant_server import Assistant, Rule
  from assistant_server.rules import default_rules

  class Dice(Rule):
      name, planners, label = "dice", ("dice.roll",), "Dice"
      def matches(self, text, state):
          return "roll a die" in text.lower()
      def answer(self, text, state, cancel, progress):
          return {"speech": "Four.", "actions": []}, {"planner": "dice.roll"}

  assistant = Assistant(rules=[*default_rules(), Dice()])
  ```

- **Recogniser.** The default is `asr.recognisers.Recognisers` with Qwen3-ASR on the GPU, plus
  Nemotron when its model is downloaded. A `DeviceSession` uses `assistant.asr` unless it
  is given `asr=`.
- **Voice.** The default is `tts.pocket.PocketVoice` (Pocket TTS on the CPU, the voice
  "alba"). Any object with `chunks` will do (`assistant_server.tts.TTS`).
- **Stores.** Memories (`memory.lists.MemoryLists`) and saved skills
  (`skills.store.SkillStore`) live in the data folder. The pages the skills are drawn in
  are `skills.pages` (and `skills.pictures` for pictures and the gallery); a device that
  serves a script library to them declares it (`page_libraries=`, docs/devices.md).

When a default cannot be built, the error says what to run: a model to download, the
`claude` command to install or sign in, or no GPU (then pass `asr=`).

## Devices

A device is one `DeviceSession`: `start_turn()`, `feed(pcm)` and a `play` callable.
Everything else (stopping playback, echo cancellation, a screen, the device's own actions,
its own end-of-speech score, events) is a keyword option, described in
[`docs/devices.md`](docs/devices.md), with the adapter protocol for a device that has its
own wire.

`python -m assistant_server.examples.computer` turns this computer into a richer device:
a wake word (openWakeWord) or Enter, echo cancellation so you can talk over a reply, and a
status page in the browser. See `src/assistant_server/examples/computer/README.md`.

## Dashboard

```bash
python -m assistant_server.dashboard --port 8780      # http://127.0.0.1:8780/
```

A live map of each request (listening, pauses and resumes, the planner, the reply), read
from the event log in the data folder; `/?history=FROM/TO` replays a past stretch. To fill
the event log, give the assistant and its sessions the same `EventLog`:

```python
from assistant_server.config import EventLog

log = EventLog()
assistant = Assistant(log=log)
session = DeviceSession(assistant, play=..., log=log)
```

See `src/assistant_server/dashboard/README.md`.

## Voice enrolment

```bash
python -m assistant_server.enrol "Sam" clip1.wav clip2.wav clip3.wav
python -m assistant_server.enrol "Sam" --record 6      # a guided recording (the audio extra)
```

At least three clips of one person speaking (the `speaker` extra). The voice signature is
saved with the name in the data folder's people file, and the assistant then names who
spoke each request.

## The data folder

Everything one install downloads or learns lives in one folder: `ASSISTANT_SERVER_DATA`, or
`build/` in the working directory. It starts empty and the assistant works with it empty.

| What | Where |
| --- | --- |
| recognisers | `models/asr/` |
| CPU models (speech detector, end of turn, speaker) | `models/turn/`, `models/streaming-turn/` |
| the voice | `models/tts/` |
| memories and preferences | `memory/` |
| saved skills | `skills/` |
| people and their voice signatures | `people/people.json` |
| the planner's working folder | `planner/` |
| recorded turns | `recordings/` |
| the event log | `events.jsonl` |

`python -m assistant_server.models status` prints each model's folder. An install made
before this layout keeps its own with a `layout.json` in its data folder: every entry of
`assistant_server.config.Layout`, each a path relative to the folder (an entry missing or
unknown is an error, never a silent default).

## Status and limits

- **The API is not stable.** `DeviceSession`'s options, the `TurnEngine` adapter protocol,
  the `Assistant` hooks and the data folder's layout will change; some names still carry
  their history (`window.Echo` in skill pages).
- **Only the Claude CLI planner** is included; it needs a signed-in `claude` command.
- **The default recogniser needs an NVIDIA GPU.** There is no CPU recogniser.
- **One CPU voice** (Pocket TTS), English.
- Tuned and tested in English, with one kind of smart speaker and a laptop. The end of
  speech defaults were fitted on recorded requests from a device with hardware echo
  cancellation.
- Linux with CUDA is the only tested platform.

## Tests

```bash
pip install -e ".[test]"
python -m unittest discover -s tests
```

They need no model and no GPU; tests that need a downloaded model skip without it.

## Licences

The code is MIT (`LICENSE`). The models are not part of it: each is downloaded from its
publisher under its own terms.

| Model | Used for | Licence | Source |
| --- | --- | --- | --- |
| Qwen3-ASR 1.7B | the recogniser | Apache-2.0 | huggingface.co/Qwen/Qwen3-ASR-1.7B-hf |
| Nemotron speech streaming 0.6B | the optional second hearing | NVIDIA Open Model License | huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b |
| TEN VAD | the default speech detector (`ten-vad` package) | Apache-2.0 with additional conditions | github.com/TEN-framework/ten-vad |
| Silero VAD | the other speech detector | MIT | github.com/snakers4/silero-vad |
| WeSpeaker ResNet34 | the speaker model | Apache-2.0 | huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34 |
| smart-turn v3.2 | the end-of-turn model | BSD-2-Clause | huggingface.co/pipecat-ai/smart-turn-v3 |
| streaming turn detection | the streaming end-of-turn model | Apache-2.0 (keep its NOTICE) | huggingface.co/strangelab/streaming-turn-detection-onnx |
| Pocket TTS, voice "alba" | the voice | CC-BY-4.0 (model; voice by Alba MacKenna) | huggingface.co/kyutai/pocket-tts-without-voice-cloning |

Audio, transcripts, voice signatures and memories stay in the data folder on your desktop.
Only the planner's request and its context go to the `claude` command, and only for
requests the rules do not answer.
