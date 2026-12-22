# assistant-server

A voice assistant that runs on your desktop for any device with a microphone and a
speaker: this computer, or a separate smart speaker that streams its microphone to it.

It runs a real home assistant every day, but as a library it is young: read
[Status and limits](#status-and-limits) first.

## Why we built it

**1. Conversations, not commands.** A smart speaker only starts a turn (its wake word, or
a button) and streams its microphone. The server decides the rest:

- when you have finished speaking, from the audio itself (a speech detector, end-of-turn
  models and two recognisers), so a pause to think does not cut you off;
- when you go on after a pause: it reopens the request and hears it as one, even once it
  has begun to plan the answer;
- whether speech over its reply is meant for it: on a device that can pause playback, the
  reply is held while a judge decides, then resumed, or dropped for an answer to the new
  request;
- which speech to ignore: another voice in the room, background talk, its own voice;
- when to listen again: a few seconds after a reply, for a follow-up without a wake word.

**2. A Claude subscription as the brain.** Requests that simple rules do not answer go to
Claude through the `claude` command, signed in with your own account (no API key):

- it plans from context: the conversation so far, who is speaking, what the device is
  doing, and the household's memories and preferences;
- it keeps those memories and preferences itself (for the household or for one person) and
  says when it saves or forgets one;
- it builds new skills by voice: a small interactive page on the device's screen, saved and
  opened again by name, and pictures kept in a gallery;
- it can search the web, read your calendar and find music through the connectors of your
  Claude account, and it uses what your device declares it can do (playing music or timers,
  say): the device carries those actions out. Travel times need a key of your own
  ([`docs/services.md`](docs/services.md)).

How the end of speech, resumes and the Claude sessions work, with two figures: [`docs/how-it-works.md`](docs/how-it-works.md).

## Requirements

- Linux and Python 3.10 or newer.
- An NVIDIA GPU with CUDA for the two speech recognisers (Qwen3-ASR 1.7B, 4.1 GB of
  weights, and Nemotron streaming 0.6B, 2.5 GB) and the voice (Breeze TTS 2, 7.7 GB of
  weights, quantized on the GPU). Measured on a 12 GB card (RTX 4070 Ti, 11,853 MiB) holding
  all three: the assistant used 9,384 MiB of it at its peak (9,852 MiB with what the desktop
  itself used), and the voice alone 3,941 MiB.
  The PyTorch that `pip` installs (2.11 from PyPI) is built for CUDA 13.0, which needs an
  NVIDIA driver of the 580 series or newer.
- 16 GB of RAM. Measured with both recognisers and the voice loaded: the assistant and the
  voice's process together peaked at 5.8 GiB resident (5,916 MiB; the voice alone 4.2 GiB),
  and on a 16 GB desktop with other programs open the available memory fell to 2.2 GiB. The
  voice's weights are read from their files as they move to the GPU, not copied into memory
  first; its text-embedding tables (1.7 GB) stay in memory, where they run.
- A Claude account, for the planner (see [One-time setup](#one-time-setup)).
- Four system packages (Debian and Ubuntu:
  `apt install python3-venv bubblewrap libportaudio2 libc++1`): venv, for the package's own
  Python environment; bubblewrap, the sandbox the actions of skills built by voice run in;
  PortAudio, for this computer's microphone and speakers; libc++, for the speech detector
  (TEN VAD).
- About 20 GB of disk: the Python environment takes about 5.8 GB (PyTorch and its CUDA
  libraries), the models 14.3 GB (13.3 GiB), of which the voice 7.7 GB.

The speech detector and the end-of-turn models run on the CPU.

## Install

```bash
git clone <this repository> assistant-server && cd assistant-server
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The package installs into its own environment (`.venv`): recent Debian and Ubuntu refuse
`pip install` into the system's Python. Activate it (`source .venv/bin/activate`) in each
new shell before the commands below. It fills about 5.8 GB.

The computer example's wake word and echo canceller are the one optional install:
`pip install -e ".[computer]"`.

## One-time setup

1. **Sign in to Claude.** Install the `claude` command (Claude Code,
   https://docs.claude.com/en/docs/claude-code/setup), then sign in with your own account:

   ```bash
   claude auth login
   claude auth status        # "loggedIn": true
   ```

   The planner runs it headless, in a folder of its own outside your projects. Its use
   follows your account's terms. The first request the planner answers makes two requests
   to Claude: the answer, and one in the background that saves the stable context (the
   instructions, memories, preferences and saved skills) for the requests after it; that
   one is made again whenever the stable context changes.

   The calendar and Spotify come through your Claude account's own connectors: to use
   them, make sure Google Calendar and Spotify are connected in your Claude account
   (Settings, Connectors); there is nothing else to install. Travel times (Google Maps)
   need a key: see [`docs/services.md`](docs/services.md), which also gives the details and
   limits (the calendar is read-only, and playing music is the device's job), and how to turn
   on reminders on your phone, which are off until you name a calendar for them.
   To see which are set up:

   ```bash
   python -m assistant_server.services
   ```

2. **Download the models.** No model is part of this package. One command fetches each
   from its publisher, at a pinned revision, checks every file's size and SHA-256, and
   prints each model's licence and source:

   ```bash
   python -m assistant_server.models download       # about 14.3 GB (13.3 GiB)
   python -m assistant_server.models status         # which files are there, at their sizes
   ```

   Large files print a line every 5 % or every 30 s, with the rate. A timeout or a dropped
   connection is tried again by itself, from where it stopped (five attempts in all); after
   that, the same command goes on where it stopped. `status` checks that every file is there
   at its pinned size (`--verify` also checks its SHA-256), shows a download that stopped
   part of the way as `partial`, and checks that the speech detector loads; the models
   themselves load when the assistant starts.

3. **Optional: teach it your voices.** Enrol each person from a few clips of their speech,
   or from a short guided recording:

   ```bash
   python -m assistant_server.enrol "Sam" clip1.wav clip2.wav clip3.wav
   python -m assistant_server.enrol "Sam" --record 6
   ```

   At least three clips of one person speaking, half a second of speech each. The first
   4 s of each clip's speech go into the voice signature, though a request is named from
   at most its first 3 s: a signature from longer clips recognises its person more often,
   while a longer stretch of a request would let strangers pass more often. Then:

   - the assistant names who spoke each request, and tells the planner;
   - memories and preferences can belong to one person: the planner reads the household's
     and the speaker's own;
   - when you go on after a pause, a short continuation in your voice is recognised, and
     someone else talking in the background is less likely to be taken for you. Without
     enrolment the check compares the new speech with the voice of the request itself.

   **Your own weights.** `ASSISTANT_SERVER_SPEAKER_MODEL=/path/to/model.onnx` replaces the
   speaker model with your own file, for instance the same model tuned on your household's
   voices; it must take the same input (`feats`) and give the same output (`embs`). Unset,
   the pinned model is used. Profiles remember which model made them: with another model,
   people keep their names but have no voice until they are enrolled again, so nobody is
   named from another model's profile. The voice bars (how close a voice must be to be
   named, or to carry on a request) were set for the pinned model; a JSON file beside yours
   with the same name (`model.json`) may give your own, any of `voice_profile.BARS`, for
   example `{"identify_floor": 0.47}`. Bars it leaves out keep the package's values.

## Quick start

### Example 1: this computer

The assistant on this computer's microphone and speakers. Press Enter, then speak; it
decides when you have finished and answers, and within a few seconds of its reply you can
go on without pressing Enter. `q` then Enter quits. It prints a line for each step: when it
listens and thinks, the words it heard (`you: ...`) and its reply (`assistant: ...`).

```bash
python -m assistant_server                  # on speakers
python -m assistant_server --headphones     # with headphones
```

The first start took 5 minutes until "Press Enter" (300 s: the recognisers about one minute,
then the voice about four, see [The voice](#the-voice)); later starts are shorter. It prints
what it is loading meanwhile. Then, asked "What time is it?", its spoken answer (a rule's)
began 2.3 s after the end of the speech; an answer from Claude takes a few seconds more.

The same in your own code:

```python
from assistant_server import Assistant
from assistant_server.devices import LocalDevice
from assistant_server.devices.local import EventPrinter

assistant = Assistant().prepare()    # every default; prepare() loads them now
LocalDevice(assistant, echo_cancelled=False, on_event=EventPrinter(recogniser=assistant.primary_asr)).run()
```

`echo_cancelled` says whether the microphone is free of the reply:

- `False` (speakers, no echo cancellation): it does not listen while it speaks, so it never
  answers its own voice; only Enter (a new turn) interrupts a reply.
- `True` (headphones, or a device that cancels its own echo): it listens all the time, and
  speech over a reply may interrupt it.

For a wake word and a real echo canceller on speakers, run the computer example:
`python -m assistant_server.examples.computer` (with the optional install; see
`src/assistant_server/examples/computer/README.md`).

### Example 2: a separate smart speaker

A smart speaker in another room streams its microphone to the server. It cancels its own
echo, has its own end-of-speech detector and a touch screen. Your code receives what it
sends, over whatever connection it has, and gives it to one `DeviceSession`. This example
is illustrative and does not run as it is: `speaker` stands for your device's own code, and
`pcm`, `sample`, `p`, `name` and `data` for what its messages carry.

```python
from assistant_server import Assistant, DeviceSession

assistant = Assistant().prepare()
session = DeviceSession(
    assistant,
    play=speaker.play,                 # reply audio to play
    stop=speaker.stop,                 # drop what is still playing
    pause=speaker.pause,               # hold the reply while speech over it is judged
    resume=speaker.resume,
    echo_cancelled=True,               # its microphone does not hear its own reply
    device_score_weight=1.0,           # count its end-of-speech score
    screen=speaker.show,               # pages to show on its screen
    actions=[{
        "name": "timer.start",
        "description": "Start a timer on the speaker",
        "arguments_schema": {
            "type": "object",
            "properties": {"seconds": {"type": "integer", "minimum": 1}},
            "required": ["seconds"],
        },
    }],
    perform=speaker.perform,           # carries out an action, returns "completed" or "error"
    state=speaker.state,               # what it is doing now, as a dict
)

# Then, as the speaker's messages arrive:
session.start_turn("wake_word")        # its wake word fired ("button" for a button)
session.feed(pcm)                      # microphone audio, all the time
session.device_score(sample, p)        # its end-of-speech score
session.tap(name, data)                # a touch on the page it shows
session.cancel()                       # end the open turn
```

**What the device must do.** The connection between the speaker and the server is the
device's own, and your code turns its messages into these calls. (An ordinary computer in
another room needs no code: see "The computer on another machine" in
`src/assistant_server/examples/computer/README.md`.)

What the assistant takes from the device:

| What | Call | Format |
| --- | --- | --- |
| a turn starts | `session.start_turn("wake_word")` or `("button")` | on its wake word or a button press; a reply playing is cut |
| microphone audio | `session.feed(pcm)` | int16 mono at 16 kHz, any length, streamed all the time (after its echo canceller) |
| the wake word's audio (optional) | `session.wake_audio(turn, pcm, speech_from=None)` | `turn`: what `start_turn` returned; int16 mono at 16 kHz, from a moment before the word up to where the turn's audio begins; `speech_from`: the sample where your detector located the word, if it knows: it helps name the speaker of a one-word request. |
| its end-of-speech score (optional) | `session.device_score(sample, p)` | `sample`: samples fed since the session began; `p` near 1 finished, near 0 speaking |
| taps on its screen | `session.tap(name, data)`, `session.close_screen()` | `name`: the page shown; `data`: what the page posted through its bridge (`AssistantBridge.post`, `skills/pages.py`; docs/devices.md) |
| its state | `state()` | a dict, read when a turn needs it |
| a cancel | `session.cancel()` | ends the open turn: its capture, plan and reply |

What the assistant returns to the device:

| What | Callable | Format |
| --- | --- | --- |
| reply audio | `play(pcm)` | int16 mono at `output_rate` (16 kHz unless set), 20 ms pieces paced at real time |
| playback control | `stop()`, `pause()`, `resume()` | cut now; hold without dropping; go on (`pause`/`resume` need `echo_cancelled=True`) |
| pages to show | `screen(page)` | a dict: `status` (`open`, `building` or `closed`), `name`, `page` (a whole HTML document that loads nothing from outside), `data` |
| actions to carry out | `perform(action, arguments)` | one of its declared `actions=`, arguments already checked against its JSON schema; returns a status or `{"status", "state"}` |
| events (optional) | `on_event(event)` | `{"event": "state", "state": "listening"}` (or `thinking`, `speaking`, `idle`), transcripts, the plan, the reply |
| what a skill's listener took (optional) | `heard(name, value, words)` | for the open page, at once, often while the person is still speaking; the request then ends in silence |

A skill written by hand can take values from what is heard with a listener: see
[Write your own skill](#write-your-own-skill).

Every option is in [`docs/devices.md`](docs/devices.md). A device whose own wire must
follow the engine frame by frame can implement the lower-level adapter instead (same page).

## The voice

The voice performs the reply rather than reading it: Breeze TTS 2 on the GPU, speaking as
Young Velvet, a voice designed from a description. The planner chooses how each reply is
delivered (excited, cheeky, sarcastic, whisper, sad, serious, dramatic, or the usual voice)
and may write a laugh or a sigh into it; asked to "say it sarcastically", it does.
`Assistant.prepare()` loads it and lets it take turns on the GPU with the recognisers; the
command and the examples call it. It is the slow part of a start: it reads its 7.7 GB of
weights, quantizes them on the GPU, compiles its depth decoder and captures CUDA graphs. The
first time it took about 4 minutes on a 16 GB desktop with little memory free (the compile
is then cached in the data folder, `models/tts/breeze-work/`); the second time 2.7 minutes
on the same desktop, and 40 to 75 s on a desktop where it starts every day.

To hear it alone: `python -m assistant_server.tts.breeze say "Hello! (laugh)" --style cheeky`
writes the reply to `speech.wav` in the current folder (`--out` names another file) and says
where; it plays nothing, so open the file in any audio player (`aplay speech.wav`).
How the voice is made, how to design or add your own and choose which one speaks, and the
styles: [`docs/voices.md`](docs/voices.md).

**Its licence is narrower than this package's.** The weights, and the audio they make when
you run them yourself, are for research and non-commercial use only (the BreezeBlue Research
and Non-Commercial License, printed by the download command). See [Licences](#licences).

## Replace a default

`Assistant()` builds each part the first time it is used. Each is one keyword:

```python
Assistant(
    planner=...,   # ask(text, state, cancel, progress=, timeout=) -> (plan, metrics)
    rules=[...],   # the rules tried before the planner (default: default_rules())
    asr=...,       # the recogniser the sessions share (assistant_server.asr.Recogniser)
    tts=...,       # the voice: chunks(text, cancel, ...) yields int16 audio at 16 kHz
    memory=...,    # memories and preferences (False: none)
    skills=...,    # the saved skills
    config=...,    # the data folder (assistant_server.config.Config)
    log=...,       # log(event, **fields)
    features=[...],  # what it can do beyond talking (see "Add a feature")
)
```

What each default is, a rule of your own, and the two judges (and how to turn them off):
[`docs/replace-a-default.md`](docs/replace-a-default.md).

## Add a feature

What the assistant can do beyond talking is a list of features. Your own is one class: the
actions the planner may propose, what it should know, and the code that carries an action
out. This one is complete:

```python
from assistant_server import Assistant, Feature
from assistant_server.services import services

class Lamp(Feature):
    name = "lamp"
    actions = {
        "lamp.set": {
            "description": "Turn the desk lamp on or off",
            "arguments_schema": {
                "type": "object",
                "properties": {"on": {"type": "boolean"}},
                "required": ["on"],
                "additionalProperties": False,
            },
        }
    }
    on = False

    def context(self, turn, state):
        state["lamp"] = "on" if self.on else "off"

    def perform(self, turn, action, arguments, identity):
        self.on = arguments["on"]  # switch the real lamp here
        return {"status": "completed"}

assistant = Assistant(features=[*services(), Lamp()])
```

"Make it a bit brighter in here" is then the planner's to understand; `perform` runs when the
answer is settled, never while the request is still being made out. `services()` are the
features every assistant has unless it is given others: the calendar, reminders, travel times
and music.
Every method a feature can have is in
[`features.py`](src/assistant_server/features.py); a feature that reads through a connector
of your Claude account, or through tools of its own, is in
[`docs/services.md`](docs/services.md#a-service-of-your-own).

## Write your own skill

Skills built by voice are made by the planner. You can also write one by hand, for a screen
device, when a page must react faster than a planner turn. The worked example is a maths
game, [`examples/skills/math-rain/`](examples/skills/math-rain/): a ball with a sum falls,
and the spoken answer is judged before it lands.

A skill is one JSON file: `name`, `triggers`, `instructions` (what the planner is told
while it is open), `html` (its page), `data` (kept between uses), and optionally
`actions` (small Python functions the planner can call, run in a sandbox), `hears` and
`lines`. Install it, or a new version of it:

```sh
python -m assistant_server.skills install SKILL.json --listener LISTENER.py --keep best
```

`--keep` names data to carry over from the installed version (the game's best score).

The page draws itself in `window.render(data)` and talks to the device through `Assistant`:

| Call | What it does |
| --- | --- |
| `Assistant.setData(data)` | saves the skill's data (the score at game over) |
| `Assistant.listen(on)` | keeps the microphone open without the wake word while a game is on |
| `Assistant.say(name)` | plays one of the skill's `lines`; false when the device cannot |
| `Assistant.onHeard = f(value, words)` | a value the listener took (the spoken answer) |
| `Assistant.onHearing = f(on)` | speech is being heard or recognised now |
| `Assistant.onSaid = f(name, ok)` | a line has finished |

`lines` are a few words each ("Great!", "No, it's seven."), made ahead in the assistant's
voice by your device, so a cheer costs no synthesis. Judging is the page's job: the
listener only decides what was said to it.

A listener is a function, `hear(hearing)`, that sees every hearing of a request while the
skill is open (both recognisers, as the person speaks) and returns None (the request goes
the usual way: "new game", "close it") or a value for the page (the request then ends in
silence). `"hears": ["numbers"]` gives a skill the built-in one, a number said as a short
answer; a listener file gives it your own (`skills/listeners.py` has what a hearing holds).
**A listener is trusted code that runs in the assistant: only you install it, from the
command line. The voice builder and the planner never write one.**

## Dashboard

```bash
python -m assistant_server.dashboard --port 8780      # http://127.0.0.1:8780/
```

A live map of each request (listening, pauses and resumes, the planner, the reply), read
from the event log in the data folder; `/?history=FROM/TO` replays a past stretch. To fill
the event log, give the assistant and its sessions the same `EventLog`. Example 1 with an
event log:

```python
from assistant_server import Assistant
from assistant_server.config import EventLog
from assistant_server.devices import LocalDevice
from assistant_server.devices.local import EventPrinter

log = EventLog()
assistant = Assistant(log=log).prepare()
LocalDevice(assistant, echo_cancelled=False, on_event=EventPrinter(recogniser=assistant.primary_asr), log=log).run()
```

With a device of your own, pass the same `log=log` to its `DeviceSession`.

See `src/assistant_server/dashboard/README.md`.

## The data folder

Everything one install downloads or learns lives in one folder: `ASSISTANT_SERVER_DATA`, or
`build/` in the working directory. It starts empty and the assistant works with it empty.

| What | Where |
| --- | --- |
| recognisers | `models/asr/` |
| CPU models (end of turn, speaker) | `models/turn/`, `models/streaming-turn/` |
| the voice | `models/tts/` |
| the voice's compile caches (TorchInductor, Triton), which make later starts shorter, and its process's log | `models/tts/breeze-work/` |
| memories and preferences | `memory/` |
| saved skills, and pictures in the gallery | `skills/default/skills/`, `skills/default/pictures/` |
| people and their voice signatures (`enrol`) | `people/people.json` |
| voices you designed or added, and which one speaks ([`docs/voices.md`](docs/voices.md)) | `voices/` |
| the planner's own files: its tool servers' settings, `calendars.json`, `google-maps.key` | `planner/` |
| recorded turns, which the dashboard replays (an integration's recorder writes them) | `recordings/` |
| the event log (when you give an `EventLog`) | `events.jsonl` |

Enrolment also creates the empty folders `voices/`, `journal/` and `recordings/`; the last two
are the places the layout keeps for an integration's own records: the package itself writes
nothing there.

Not in the data folder:

- the folder the `claude` command runs in for the planner and the judges:
  `~/.cache/assistant-server/planner-cwd` (`ASSISTANT_SERVER_PLANNER_CWD` names another),
  empty, outside any repository so that no project's instructions reach the planner;
- the `claude` command's own files: its sign-in, and the sessions the planner saves under
  `~/.claude/projects/` (in the folder named after the one above). The planner deletes each
  session once nothing uses it, and at start those an earlier run left behind for more than
  an hour.

`python -m assistant_server.models status` prints each model's folder. An install made
before this layout keeps its own with a `layout.json` in its data folder: every entry of
`assistant_server.config.Layout`, each a path relative to the folder (an entry missing or
unknown is an error, never a silent default).

## Status and limits

- **The API is not stable.** `DeviceSession`'s options, the `TurnEngine` adapter protocol,
  the `Assistant` hooks and the data folder's layout will change.
- **Only the Claude CLI planner** is included; it needs a signed-in `claude` command.
- **The default recognisers need an NVIDIA GPU.** There is no CPU recogniser.
- **One voice**, English, on the GPU, for research and non-commercial use only (its
  licence). There is no CPU voice; any object with `chunks(text, cancel, ...)` can be given
  as `Assistant(tts=...)`.
- Tuned and tested in English, with one kind of smart speaker and a laptop. The end of
  speech defaults were fitted on recorded requests from a device with hardware echo
  cancellation.
- Linux with CUDA is the only tested platform.

## Security

What the package protects against and what it does not (anyone who can speak to the
microphone can ask it things), how the sandbox and the page checks work, and how to report
a problem: [`SECURITY.md`](SECURITY.md).

## Tests

```bash
python -m unittest discover -s tests
```

They need no model and no GPU; tests that need a downloaded model skip without it.

## Licences

The code is MIT (`LICENSE`), except two things in the repository that are not ours (both
listed in `NOTICE`): the voice's inference code, carried from its publishers and
adapted, Apache-2.0 (`src/assistant_server/tts/breeze/third_party/`), and Young Velvet's
reference clip (`src/assistant_server/tts/breeze/voices/young-velvet/reference.wav`), audio
the Breeze TTS 2 model generated for us from the voice's description, which is under the
model's terms for self-hosted outputs: research and non-commercial use only (`NOTICE.md`
beside it). The models are not part of the repository: each is downloaded from its publisher
under its own terms.

| Model | Used for | Licence | Source |
| --- | --- | --- | --- |
| Qwen3-ASR 1.7B | the recogniser | Apache-2.0 | huggingface.co/Qwen/Qwen3-ASR-1.7B-hf |
| Nemotron speech streaming 0.6B | the second hearing | NVIDIA Open Model License | huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b |
| TEN VAD | the speech detector (`ten-vad` package) | Apache-2.0 with additional conditions | github.com/TEN-framework/ten-vad |
| WeSpeaker ResNet34 | the speaker model | Apache-2.0 | huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34 |
| smart-turn v3.2 | the end-of-turn model | BSD-2-Clause | huggingface.co/pipecat-ai/smart-turn-v3 |
| streaming turn detection | the streaming end-of-turn model | Apache-2.0 (keep its NOTICE) | huggingface.co/strangelab/streaming-turn-detection-onnx |
| Breeze TTS 2 | the voice | BreezeBlue Research and Non-Commercial License: the weights **and the audio they make** for research and non-commercial use only | huggingface.co/BreezeBlue/Breeze-TTS-2 |

Audio, transcripts, voice signatures and memories stay in the data folder on your desktop.
Only the planner's request and its context go to the `claude` command, and only for
requests the rules do not answer.
