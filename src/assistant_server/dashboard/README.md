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
transcripts and replies. `--no-live` serves history replays only.

## Video replays (optional)

```bash
python -m assistant_server.dashboard.replay FROM TO out.mp4 --port 8780
```

Renders a stretch frame by frame (the page's `window.renderAt(seconds)`) with each turn's
recorded microphone audio placed at its start. It needs Firefox (Marionette) and ffmpeg,
found on `PATH` or given with `--firefox` and `--ffmpeg` (or `ASSISTANT_DASHBOARD_FIREFOX`,
`ASSISTANT_DASHBOARD_FFMPEG`), plus `numpy` and `soundfile`. Neither program is bundled. The
dashboard server must be running. Temporary files go to `--work`, else the system's
temporary folder, except for a Firefox installed as a snap, which cannot read `/tmp`: then
they go to `~/assistant-dashboard-render`.

## Inputs

Both come from the data folder (`assistant_server.config.Config`):

| Input | `Config` property | Format |
| --- | --- | --- |
| event log | `event_log` | one JSON object per line, in time order: `{"at": epoch seconds, "event": name, ...}` |
| turn records | `recordings` | `<turn id>/session.json`, rewritten on every stage update |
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

Two things the observation events do not carry yet, so a pipeline that writes only those
cannot drive the planner lines: the words a planner works on (`request` and `revision` on
`planner.started`), and a planner stopping with its reason (`planner.stopped`). Until
they exist the page reads the turn records.
