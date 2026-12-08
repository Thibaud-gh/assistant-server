# Dashboard: the lines page

A live map of what the pipeline does with each request, drawn as metro lines: listening,
pauses and resumes, every planner that starts (and why it stops), the judge's verdicts,
the answer and the reply's voice, barge-ins. It is read-only: it reads what the pipeline
already writes into the data folder and changes nothing.

```bash
python -m assistant_server.dashboard --port 8780            # the data folder: ASSISTANT_SERVER_DATA, else ./build
python -m assistant_server.dashboard --data /path/to/data --wake-word Computer
```

| Page | What it shows |
| --- | --- |
| `http://127.0.0.1:8780/` | live: follows the running pipeline |
| `/?history=FROM/TO` | replays a past stretch of the log (epoch seconds or ISO UTC times, e.g. `2026-01-31T09:44:40Z`) |
| `/?history=FROM/TO&t=SECONDS` | one frozen moment, SECONDS after FROM |
| `&speed=2`, `&from=SECONDS` | replay speed and start |
| `&join=SECONDS` | turns less than this far apart share one map (default 10) |
| `&wake=NAME` | names the wake word on the page (also `--wake-word`) |

The server listens on 127.0.0.1 only unless `--host` says otherwise: the page shows
transcripts and replies. `--no-live` serves history replays only. The page loads nothing
from the network (system fonts) and plays no sound.

`--alias "Name=Other name"` (repeatable) shows Other name wherever the page would show
Name: transcripts, replies, plans, labels. Whole words, case ignored. It changes only what
is shown, for showing a replay to others; spoken names stay in the sound.

## Video replays (optional)

```bash
python -m assistant_server.dashboard.replay FROM TO out.mp4 --port 8780 [--alias "Name=Other"]
```

Renders a stretch frame by frame (the page's `window.renderAt(seconds)`), with a soundtrack of
both sides of the conversation at their real times:

- **the people**: each turn's recorded microphone audio (its audio file, then its monitor
  file, which goes on while the reply plays) placed at the turn's start;
- **the assistant**: each reply where the device played it. A turn recorded with its reply
  (`reply_audio`, below) has it exactly as sent to the device; each frame is placed at its
  sending time plus `voices.DEVICE_DELAY` (0.35 s: a smart speaker's last frame ends 0.37 to
  0.42 s after it is sent). Frames still in the device when the reply was held for a
  barge-in play once it is released; those still there when it was stopped never play.
  Older turns have no reply audio: their replies are silent, unless said again (below).

Each side is raised to speech level on its own (a microphone is usually quiet) and a soft
limiter keeps bangs in check. A device that cancels its own echo leaves a faint copy of the
reply in the microphone: while the assistant speaks, the microphone's quiet moments (more
than 15 dB under speech) are lowered by 18 dB, so the reply is not heard twice, while
speech over the reply, which is louder, stays as it was. The video is mono AAC at 16 kHz
under H.264 at 1080x675.

`--alias` replaces names on screen as on the live page. `--voices FOLDER` uses replies said
again for turns recorded without their reply: the video then says so in a corner of the
picture and in its metadata (`comment`). Firefox (Marionette) and ffmpeg are found on `PATH`
or given with `--firefox` and `--ffmpeg` (or `ASSISTANT_DASHBOARD_FIREFOX`,
`ASSISTANT_DASHBOARD_FFMPEG`), plus `numpy` and `soundfile`. Neither program is bundled. The
dashboard server must be running. Temporary files go to `--work`, else the system's
temporary folder, except for a Firefox installed as a snap, which cannot read `/tmp`: then
they go to `~/assistant-dashboard-render`.

### Replies said again

For turns recorded before their reply was, the reply can be synthesised again from its
words and placed as if recorded. Two steps:

```bash
python -m assistant_server.dashboard.voices FROM TO said/replies.json   # 1. the list
# synthesise each listed reply to said/<its wav>, with your voice
python -m assistant_server.dashboard.replay FROM TO out.mp4 --voices said   # 2. the video
```

`replies.json`: `{"format": 1, "from", "to", "device_delay", "replies": [...]}`, one entry
per reply of the turns that began between FROM and TO:

| Field | Meaning |
| --- | --- |
| `wav` | the file to write next to the list; absent when the turn has its reply recorded (`recorded: true`) |
| `session`, `piece` | the turn, and which of its replies (1 for the first) |
| `text` | the words exactly as given to the voice (vocal events such as "(laugh)" included); `text_complete` is false when the record kept only its first 800 characters |
| `streamed` | `whole`: the voice was given the whole text at once |
| `voice` | the voice's name, from the last `tts.*` log event with a `voice` field (null if none) |
| `style` | the delivery style the planner chose (the turn's `tts.request` `voice`; null: the plain voice) |
| `start`, `end` | when the reply began and stopped playing (epoch seconds; `start_iso`, `end_iso` in UTC), pauses included |
| `pauses` | `[{"at": seconds into its audio, "for": seconds}]`: held for a barge-in, then resumed |
| `cut` | seconds into its audio where it stopped for good (null: played whole); `why` says what happened |

The WAV for each entry: the whole `text`, said once from start to end in that voice and
style, with no silence added before it: mono (or stereo, mixed down), any sample rate
(resampled to 16 kHz), 16-bit or float. The replay plays it from `start`, inserts the
`pauses` and stops it at `cut`, all in seconds of its audio: a voice that speaks at another
pace is cut at a slightly different word. A missing WAV leaves that reply silent.

## Inputs

Both come from the data folder (`assistant_server.config.Config`):

| Input | `Config` property | Format |
| --- | --- | --- |
| event log | `event_log` | one JSON object per line, in time order: `{"at": epoch seconds, "event": name, ...}` |
| turn records | `recordings` | `<turn id>/session.json`, rewritten on every stage update; its audio files beside it (video replays) |
| skill builder | `custom_skills` | `<profile>/session.json` of the skill store (`{"session": {"status", "name", "draft"}}`) |

### The event log

Events the page draws (anything else is ignored):

| Log event | Fields used | Observation event (public interface) |
| --- | --- | --- |
| `device.event` `wakeword` | `data.session` (the turn id) | `turn.started` (`turn_id`, `trigger`) |
| `device.event` `endpoint.speech.end` | `data.session` | `endpoint.proposed` with `source: "device"` |
| `device.event` `playback.complete` | `data.session` | `reply.ended` |
| `device.event` `session.cancel` | `data.session`, `data.reason` | (device side of `turn.cancelled`) |
| `device.event` `interaction.listening` | | `listening` |
| `device.event` `playback.paused` / `playback.resumed` / `playback.stopped` | `data.session` | (device side of `barge.*`) |
| `device.event` `skill.result`, `skill.close`, `device.local_command` | `data.session`, `data.action`, `data.status` | `action.done` |
| `device.event` `speech.end` | `data.session` | (the device's own detector) |
| `device.event` `skills.state` | `data.music` (`playing`, `title`, `artist`) | (device state) |
| `judge.verdict` | `session`, `verdict`, `took_ms`, `ended`, `round`, `stale`, `error`, `first`, `now` | `judge.verdict` |
| `barge.paused`, `barge.verdict`, `barge.resumed`, `barge.stopped` | `session`, `verdict`, `why`, `took_ms`, `next_session`, `dropped_session`, ... | the same names |
| `assistant.cancelled` | `session`, `reason` | `turn.cancelled` |
| `assistant.timeline` | `session` | `turn.ended` |

The observation event names in the right-hand column are read too, with `turn_id` as the
turn: `turn.started` (its `trigger` `follow_up` or `barge_in` sets how the turn started),
`reply.ended`, `listening`, `turn.cancelled`, `turn.ended`, and `endpoint.proposed` from
the device.

### Turn records

`session.json` of each turn, of which the page reads:

- `session`: the turn id; `created_at`: its start (the wake word event's time wins);
- `device_source`: how it started: `wakeword`, `followup` (the window after a reply, or
  more speech) or `bargein` (speech over a reply);
- `hypothesis_history`: `[{received_after_wake_ms, model, text, final}]`, what each
  recogniser heard and when (`qwen` is shown as the main recogniser, `nemotron` as the
  second);
- `pipeline_events`: the stage updates, in order. Each has `stage`, and usually `state`
  (`active`, `complete`), `label`, `elapsed_ms` (since the turn started) and `revision`
  (which hearing of the request it plans). `context` and `timeline` rows are dropped
  before the page sees them (the context holds the memories given to the planner).
  Records written before the planner's stage was renamed say `gpt` for `planner`: the
  server reads them as `planner` (server.OLD_STAGES), so old turns still replay.

| Stage update | The page reads | Observation event |
| --- | --- | --- |
| `listening` | the start of listening | `turn.started` |
| `endpoint`, label "Possible ending ..." | a pause: listening stops | `endpoint.proposed` |
| `endpoint`, label "More speech ..." | a resume: listening restarts | `resume.accepted` |
| `endpoint`, label "Nothing new ..." | the plan set aside answers | (`resume.refused` after a resume) |
| `endpoint`, label "Continuing your request ..." (first 2 s) | the wake word said again mid-request: one map | `turn.started` with the previous turn still open |
| `speculation.input` | a planner starts on `request` (its words) for `revision` | `planner.started` (needs `request`, `revision`) |
| `speculation.cancelled` | a planner stops: `reason`; its `elapsed_ms` is the planner's age | (none yet: `planner.stopped`) |
| `nlu`, `state: complete` | the rules' verdict; a label starting "Needs" means the planner answers | `rule.matched` |
| `planner`, label "... first token ..." | the planner starts writing | `planner.progress` `first_token` |
| `planner`, `state: complete` | the planner is ready | `planner.ready` |
| `tool`, `active` / `complete` | a tool call on the planner's line: `label`, `duration_ms` | `planner.progress` `tool` |
| `commit`, `state: complete` | the answer is chosen (`revision`) | `turn.committed` |
| `device`, label "skill.open · completed" (and other `skill.*`, `picture.*`) | the skill builder frame | `skill.changed`, `action.done` |
| `reply` | the reply text (`label`) | `reply.started` (`text`) |
| `tts`, label "... speaking" | the first sound of the reply | `reply.started` |
| `done` | the turn ended; `metrics.asr_alternatives`, `metrics.asr_second_hearing` | `turn.ended` |
| `cancelled` | the turn stopped: `reason` (`new_wake`, `barge_ignored`, ...) | `turn.cancelled` |

For video replays the record also gives `created_at` (when its audio files begin),
`audio_file` and `monitor_audio_file` (the microphone, 16 kHz mono), and, when the turn was
recorded with its reply (a recording with `reply_write`, `session.engine` "Recordings"),
`reply_audio`: one entry per piece of speech,
`{"file": "reply-1.wav", "speech_id", "interim", "segments": [[ms, first sample, samples], ...],
"marks": [[ms, event], ...]}`. The file holds the frames as sent to the device (16 kHz
PCM16, after the level), one after the other; a segment is a run of frames sent 20 ms apart,
starting `ms` after `created_at`; marks are `held` and `released` (a barge-in's pause),
`end` (sent whole) and `cut` (stopped part way).

Two things the observation events do not carry yet, so a pipeline that writes only those
cannot drive the planner lines: the words a planner works on (`request` and `revision` on
`planner.started`), and a planner stopping with its reason (`planner.stopped`). Until
they exist the page reads the turn records.
