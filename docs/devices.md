# Devices

A device is anything with a microphone and a speaker: this computer, a Raspberry Pi, a
satellite speaker, a phone app. It talks to the assistant through one `DeviceSession`.

## The simple case

```python
from assistant_server import Assistant, DeviceSession

assistant = Assistant()
session = DeviceSession(assistant, play=speaker.write)

session.start_turn()        # your wake word fired, or a button was pressed once
session.feed(pcm)           # microphone audio, 16 kHz mono int16, all the time
```

That is a complete device. The session decides when the request ends (its own end of
speech, from the microphone audio alone), answers through `play` (int16 mono, 20 ms
pieces paced at real time) and listens a few seconds for a follow-up without a new
trigger. It assumes no screen, no echo cancellation and no detector on the device.

`python -m assistant_server` runs exactly this on this computer's microphone and speakers
(`assistant_server.devices.LocalDevice`, Enter starts a turn); with `--headphones` it sets
`echo_cancelled=True`, as the microphone then does not hear the reply.
`assistant_server.devices.FileDevice` uses a WAV file as the microphone, for tests and
offline runs.

## Options

Everything else is a keyword option of `DeviceSession`; each adds one thing. The class
docstring has the same table, and `__init__`'s docstring says more about each.

| Option | Default | What it adds |
| --- | --- | --- |
| `stop=` | None | a callable that cuts playback now (a new turn, a barge-in, a cancel) |
| `echo_cancelled=` | False | the microphone is echo-cancelled: speech over a reply may interrupt it |
| `pause=` / `resume=` | None | callables: hold a reply while a judge decides about speech over it (with `echo_cancelled=True`; `Assistant.barge_pause`, on by default) |
| `device_score_weight=` | 0.0 | weight of the device's end-of-speech score (`session.device_score`) |
| `screen=` | None | a callable that shows the assistant's pages; taps come back with `session.tap` |
| `page_libraries=` | None | scripts the device serves to those pages (three.js, say): pages may load them |
| `actions=` / `perform=` | None | the device's own actions (JSON schemas) and what carries one out |
| `state=` | None | a callable giving the device's state (a dict) to the rules and the planner |
| `on_event=` | None | a callable given observation events (state, transcripts, plan, reply) |
| `output_rate=` | 16000 | the sample rate `play` receives |
| `output_latency_s=` | 0.6 | how long after the last sample given to `play` the reply may be heard |
| `gate=` | None | a callable that may refuse a new turn (several devices on one recogniser) |

Advanced: `asr=` (the recogniser, default `assistant.asr`), `endpoint=` (your own
end-of-speech detector), `models=` (the CPU models of the package's own), `log=` and
`tuning=` (the engine's tuned settings).

The planner offers one set of device actions per process: sessions open at the same time
must declare the same `actions=` (a session with other actions raises `ValueError`); they
go when the last session that declared them closes.

Without echo cancellation the microphone reaches nothing while a reply may be audible
(until `output_latency_s` after its last sample), so the assistant never answers its own
voice; a new `start_turn` still interrupts a reply. `echo_cancelled` may change during a
session: the computer example sets it once its canceller has settled on the room.

The calls in are `start_turn()`, `feed(pcm)`, `wake_audio(turn, pcm, speech_from=None)`, `device_score(sample, p)`,
`tap(name, data)`, `close_screen()`, `cancel()` and `close()`. Each is queued and done in order on the
session's own thread; your callables are never called with the engine's lock held, and
`play` runs on a thread of its own.

## Pages and their bridge

`screen` gets a dict: `name`, `page` (one complete HTML document that loads nothing from the
network), `data` and, when the page saved some, `state`; a `status` of "closed" takes the
page away. The device shows `page` in a web view and gives the page one object,
`AssistantBridge`, with two methods that take a JSON string:

- `post(json)`: new data after a touch: `session.tap(name, data)`;
- `save(json)`: what the page keeps of itself (a drawing): `session.tap(name, state=state)`.

To give the page new data without loading it again (the same `page` with other `data`),
the device calls `window.__assistantShow(data, state)` in it. Inside the page, a screen
the planner wrote calls `Assistant.setData(...)`, `Assistant.setState(...)` and
`Assistant.state()` (`skills/pages.py`). The computer example's `screen.html` does all of
this for a page in a browser frame.

The page is written by the planner, so the web view must hold it (`SECURITY.md`): block
every network load (the page's policy already allows none, but a policy cannot stop a
navigation), refuse every navigation away from the page and every new window, give it no
file or content access, and pass only the bridge. Limit what one bridge call may carry
(the server refuses data over 4,000 characters and state over 16,000). On Android:
`setBlockNetworkLoads(true)`, `setAllowFileAccess(false)`, `setAllowContentAccess(false)`,
`setSupportMultipleWindows(false)`, and `shouldOverrideUrlLoading` returning true.

## Page libraries

A page the assistant draws (a skill built by voice, a picture) loads nothing from outside:
its policy and the package's check refuse any external script. A device that serves a
script library to its pages declares it, and pages may then load exactly that:

```python
from assistant_server.skills.pages import PageLibrary

three = PageLibrary(
    "three.js",
    "https://my.device.example/three.min.js",  # where the device serves it
    'A skill or picture screen can draw in 3D: put <script src="https://my.device.example/'
    'three.min.js"></script> before its own script, then use window.THREE. Keep the scene small.',
)
session = DeviceSession(assistant, play=speaker.write, screen=show, page_libraries=[three])
```

A page may load the library only with that exact tag, `<script src="URL"></script>`; its
URL joins the page's content security policy, and the planner reads the `note` on every
turn about a skill or picture. A picture that loads a library is a still in the gallery
(the snapshot it took of itself), never a live frame. The declaration holds for the whole
process (like the device's `actions=`).

## Events

`on_event` gets dicts `{"event": name, ...}`:

- `state`: `listening`, `thinking`, `speaking` or `idle`, when it changes;
- `refused` (reason, trigger): the gate refused a turn;
- `cancelled` (turn_id, reason): `cancel()` ended a turn;
- the assistant's events for this session's turns: `turn.started`, `transcript.partial`,
  `transcript.final`, `endpoint.proposed`, `plan.ready`, `reply.started`, `reply.ended`,
  `turn.ended` and the others `Assistant.observe` lists.

## A richer example

`assistant_server.examples.computer` is the same session with a wake word (it calls
`start_turn`), an echo canceller (it sets `echo_cancelled`) and a browser page (the
`screen`). Its README shows how the parts fit, and how to run them on one machine with the
assistant on another.

## A device with its own wire

`DeviceSession` is the turn engine (`assistant_server.session.TurnEngine`) with a built-in
adapter. A device whose protocol must follow the engine frame by frame (its own framing of
the reply audio, its own capture state, its own pause) can instead implement the engine's
callbacks itself: `assistant_server.session.adapter.DeviceAdapter` lists them. Most devices
never need this.

The engine is also the session the assistant's turns run on, and
`assistant_server.session.TurnSession` lists everything a turn asks of one. The engine answers
most of it. What a device may have or lack is an attribute with a default, set on the engine by
the device that has it:

| On the engine | Default | What |
| --- | --- | --- |
| `gateway` | none | `dispatch(request)`: the device's state ("skills.state") and its own actions |
| `skill_update(screen, owner=None)` | none | draws a skill's, a picture's or a card's screen |
| `memory_changed(changes, owner)` | none | names what was just remembered or forgotten |
| `page_libraries` | `False` | the device serves the libraries declared with `assistant_server.skills.pages.declare_libraries(...)`: the planner reads their notes |
| `skill_hearing`, `skill_heard(name, value, words, owner=None, ms=None)` | `False` | the open page takes the values its skill's listener hears |
