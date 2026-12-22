# Security

## Reporting a problem

Please open a GitHub security advisory on this repository (the repository's Security tab,
"Report a vulnerability"), not a public issue. Say what an attacker can do, how, and with
which version (a commit); a short script or recording that shows it helps. We will answer
in the advisory.

## What this package is, seen from an attacker

It runs on one person's computer at home. It listens to a microphone, sends what it hears
to Claude (through the `claude` command, signed in with that person's account), lets the
planner search the web, read their calendar and search Spotify, runs small programs the
model wrote (a skill's actions), shows pages the model wrote on a device's screen, keeps
memories, preferences, voice signatures and recordings in a data folder, serves two local
web pages (the dashboard and the computer example's screen), downloads models, and runs the
voice in a worker process of its own. If you set it up, the computer example also listens on
your network for its other half on another computer.

Most of what it does is decided by a model from text that anyone can influence: what is
said in the room, a web page in the search results, the title or description of a
calendar event (anyone can send an invitation), the name of a playlist. So the package
treats the planner's output as untrusted: it checks every plan before acting on it, and
limits what the planner, the code it writes and the pages it writes can reach.

### What it protects against

- **Model-written code harming the computer.** A skill's actions run in a sandbox (below),
  never in the host: no network, no home folder, nothing writable, limited time, memory,
  processes and output.
- **Model-written pages reaching the network.** A page may load nothing from outside and
  contact nothing (its policy and the package's check), and in the computer example it
  cannot leave its frame. A page can change only its own skill's data, within its size
  limits.
- **The planner doing more than answering.** Its only tools are the web search, the read
  tools of the calendar and Spotify connectors (their write tools are refused by name, and
  every other connector of the account is switched off), and the package's own travel-time
  tool. It has no shell, no file access and no web fetch. What it may make happen is a
  plan: speech, the actions the device declared (each checked against its JSON schema),
  memory updates (at most four a turn, each a short line), skill and picture changes, and,
  only if you turned them on, reminders on one calendar.
- **Writing to your accounts.** Nothing does, with one exception that is off until you turn it
  on: reminders, events added to the one calendar you named for them ("Reminders", below).
  A played Spotify item must come from that request's own search.
- **Other web pages in your browser.** The dashboard answers only requests addressed to
  this computer (so a web page cannot read it through DNS rebinding); the computer example's
  screen needs a token made for each run.
- **Others on your network, when the computer example runs on two machines.** Only a computer
  with the link file can connect, and nobody in between can read or change the audio.
- **Other users of the computer.** Memories, preferences, skills, people, voice signatures,
  the event log and the planner's files are created readable by their owner only.
- **Tampered downloads.** Every model file has a pinned size and SHA-256, checked before it
  is kept; file names come from the package, never from the network; models load from
  safetensors, ONNX and NumPy files without pickles, and `trust_remote_code` is never set.

### What it does not protect against

- **Anyone who can speak to the microphone can ask it things**, as you can: hear the
  calendar, hear or change memories, build or open skills, and use whatever actions the
  device declared. A voice in a video or on the radio counts. Naming who spoke (enrolment)
  personalises answers; it is not authentication.
- **Prompt injection is reduced, not prevented.** A web page, a calendar event or a
  playlist can carry instructions. The planner is told to treat titles, labels and
  transcripts as data, not instructions, and the limits above bound what it can do, but a
  planner that follows such text can still say something false, save a memory that steers
  later answers, play music, start a timer, set a reminder (when they are on), or build a skill whose screen shows what the
  planner knows. Each memory saved is reported (a `memory.saved` mark on the turn, and the
  session's `memory_changed` when an integration gives one) and a skill being built is on
  the screen: watch for ones you did not ask for, and delete them.
- **What goes to Claude.** Each request the rules do not answer sends the transcript, the
  conversation so far, the memories and preferences, the saved skills' descriptions, who is
  speaking and the device's state to Claude through the `claude` command, under your
  account's terms. The judges send the words they judge. Connector calls (calendar,
  Spotify) are made by Claude for your account; travel times send the two places and the
  time to Google with your key.
- **A device's own screen.** The package sends complete pages; the device shows them. It
  must keep them in a web view that blocks network loads and navigation (see
  `docs/devices.md`, "Pages and their bridge"). A page's script can always try to navigate
  away: only the web view can stop it.
- **A device's own actions.** The planner can call any action a device declares, on any
  turn. Declare only actions you would let anyone in the room trigger.
- **Someone with your user account**, or root, on this computer: they can read the data
  folder and change the code.
- **The dashboard on the network.** It binds to 127.0.0.1 and has no authentication; with
  `--host` set to an address on your network, anyone on it can read every transcript.
- **The `claude` command itself, the connectors, and the models' publishers** are trusted.

## The mechanisms

### The sandbox of skill actions (`skills/sandbox.py`)

Each action runs in a fresh `python3` started by bubblewrap:

- only `/usr` (read-only) and an empty `/tmp`; no `/home`, `/etc`, `/proc` or `/dev`;
- new namespaces for everything, so no network (not even the host's loopback);
- a new session (it cannot type into a terminal), a clean environment, and it dies with
  the host;
- 2 s of CPU, 512 MiB of address space, no file written, no core dump; no new process or
  thread (a fork bomb ends at its first fork); 3 s of wall-clock time;
- at most 64,000 bytes of output and of errors are read: past that it is killed;
- its result must be a JSON object of at most 4,000 characters, checked like any skill
  data.

It reads the skill's data and the action's arguments, and only returns new data.
Everything under `/usr` is readable to it (programs and libraries; nothing personal on a
usual system). bubblewrap needs unprivileged user namespaces; where they are switched off,
a skill with actions is refused with bubblewrap's message.

### Model-written pages (`skills/pages.py`)

Every page is checked (`check_html`) and wrapped in one document whose content security
policy allows no network (`default-src 'none'`, inline scripts and styles, `data:` images,
and the script libraries a device declared, nothing else). The check refuses frames,
objects, forms, `<meta>`, `<base>`, `<link>`, external addresses in attributes and styles,
`fetch`, XHR, WebSocket, EventSource, `sendBeacon`, dynamic imports and WebRTC, which no
policy governs. A page talks to the server only through its bridge: `post` gives its
skill's new data (a JSON object of at most 4,000 characters), `save` its own state (at most
16,000), and only for the skill on screen.

The computer example shows pages in a frame with `sandbox="allow-scripts"` (no popups, no
navigation of the page, no access to it), served with a policy whose `frame-src` allows
only its own address (the frame cannot be sent elsewhere) and no referrer.

### The planner (`planner/claude_cli.py`)

The `claude` command runs headless in an empty folder of its own outside any repository
(`~/.cache/assistant-server/planner-cwd`, mode 0700), with only project settings (none:
your own settings, hooks and permissions are not read), `--tools WebSearch`, an explicit
`--allowedTools` list and `--disallowedTools` for every connector tool it must not use.
API-key variables are removed from its environment, so it uses your subscription login.
Its answer must match a JSON schema, and the host validates the plan again before anything
is done.

### Reminders (`services/reminders.py`, `services/reminder_guard.py`)

The one thing in the package that writes to an account of yours. It is off until
`calendars.json` names a calendar for it (`docs/services.md`), and then:

- The planner only proposes `reminder.set`, a few words and a time. It never has the
  calendar's write tools: they stay refused by name. Nothing is written while plans are being
  made; the action is carried out once, when the answer is committed.
- The package builds the event: your reminders calendar, "Reminder: " and the words (120
  characters at most), five minutes long, one alert at its start. A time that has passed or is
  more than a year ahead is refused, and then no process starts.
- A separate one-shot `claude` process sends it. It has no built-in tool, `create_event` is
  the only tool it is allowed, and the calendar's other tools and every other connector are
  refused by name.
- A guard (a `PreToolUse` hook, run by the `claude` command before the call) compares the call
  with the event as built and refuses anything else: another calendar, title or time, guests, a
  place, a repeat, a link, an attachment, a second call. If the guard itself fails, the call is
  refused.
- The event reaches the guard in a file readable by you only, deleted afterwards; the
  calendar's ID is on no command line. `planner/reminders/guard.log` keeps each decision, without
  the calendar or the text.
- The assistant says a reminder is set only when the guard let the call through and the
  calendar answered without an error.

What remains: anyone who can speak to the microphone can add a reminder to that calendar, and
text the planner reads could make it add one you did not ask for. It cannot read, change or
delete anything through this, or invite anyone.

### The local web pages

- The dashboard (`python -m assistant_server.dashboard`) binds to 127.0.0.1, serves only
  `GET`, sends no CORS headers, and refuses a request whose `Host` is not an IP address,
  `localhost` or this computer's name.
- The computer example's screen binds to 127.0.0.1; every request needs the run's token
  (compared in constant time), request bodies are limited to 64,000 bytes, and the page
  cannot be framed by others.

### The computer example on two machines (`examples/computer/link/`)

Off unless you run it. It listens only on the addresses you gave `prepare`. The connection
is TLS; the laptop accepts only the certificate in its link file (compared by SHA-256), and
the desktop only a laptop that proves it has the file's secret (an HMAC-SHA256 of a random
challenge, compared in constant time; the secret itself is never sent). The link file, the
certificate and its key are readable by their owner only. The file is a key: whoever copies
it can talk to the assistant and see its replies and screens until you make a new one (the
example's README says how).

### Downloads (`models.py`)

`python -m assistant_server.models download` fetches each file from its publisher at a
pinned revision over HTTPS, refuses one larger than its pinned size, and keeps it only when
its SHA-256 matches. At start the models' sizes are checked (`status --verify` checks every
hash).

### Subprocesses and secrets

Every subprocess (the `claude` command, bubblewrap, the voice's worker, `xdg-open` for a
Spotify link) is started with an argument list, never a shell. The Google Maps key is read
from `GOOGLE_MAPS_API_KEY` or `google-maps.key` in the planner's folder of the data folder
(make it 0600), sent only in a request header to Google, and never logged or put in an
answer or an error.
