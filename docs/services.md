# Services: calendar, reminders, music and travel times

Four services connect the assistant to your own accounts. Each is optional, and the
assistant works without any of them. When you ask for something that needs a service that
is not set up, it says so in one sentence that names what to do, for example "The calendar
isn't connected yet: connect Google Calendar in your Claude account." It never makes up an
answer instead. (Reminders are the exception: while they are off, nothing mentions them.)

**All of them only read, except reminders**, which add events to one calendar you name.

| Service | What you can ask | What you set up |
| --- | --- | --- |
| [Calendar](#calendar) | "What's on tomorrow?", "When is the dentist?" | connect Google Calendar in your Claude account |
| [Reminders](#reminders) | "Remind me to call the dentist at six" | connect Google Calendar, and name a calendar for them |
| [Music](#music) | "Play some jazz", "Play Get Lucky" | connect Spotify in your Claude account, and use a device that can play |
| [Travel times](#travel-times-google-maps-key) | "How long to the station by bike?", "When do I need to leave for my 3 o'clock?" | a Google Maps Platform key in the data folder |

The assistant looks for the connectors of your account when it starts. **Restart it after you set up a
service.**

## Check what is set up

```bash
python -m assistant_server.services
```

It lists each service as `set up` or `not set up`. For one that is not set up it prints
the sentence the assistant says, and where the key goes. It asks the signed-in `claude`
command which connectors of your Claude account are connected (`claude mcp list`, which
takes a second or two), and looks for the travel key in the data folder.

## Calendar

**What it gives.** The assistant reads your Google Calendar: what is on a day, when an
event starts, the next appointment. It can only read. It cannot add, change, delete or
answer events ([reminders](#reminders) are a service of their own).

**Set it up.**

1. On claude.ai, signed in with the same Claude account as the `claude` command, open
   **Settings**, then **Connectors**.
2. Find **Google Calendar** and choose **Connect**.
3. Sign in to the Google account whose calendar you want, and allow access.
4. Restart the assistant.

There is nothing else to do. The assistant then reads the calendars that Google account
can see (its own calendar by default).

**Optional: choose which calendars are read.** Put a file called `calendars.json` in the
`planner/` folder of the data folder. It can name up to three calendars:

```json
{"calendars": [{"name": "Family", "id": "<the calendar ID>"}]}
```

The ID is under the calendar's **Settings and sharing** in Google Calendar, in the
**Integrate calendar** section. Once the file is there, every read must name one of these
calendars, and an answer read from any other calendar is refused before it is spoken. The
two tools that cannot be limited to one calendar (searching events and listing calendars)
are then switched off. Remove the file to read every calendar again.

**Check it.** `python -m assistant_server.services` shows `calendar  set up`, and which
calendars are read.

**What goes where.** Your request and its context go to Claude, as for every request the
assistant's rules do not answer. When Claude reads the calendar, it does so through the
Google Calendar connector of your Claude account, and the events it reads come back to
Claude to make the answer.

**Limits.** Read only. The calendars are those of the Google account you connected, not
of everyone in the house. An event's place is read, but the assistant does not say full
street addresses aloud.

## Reminders

**What it gives.** "Remind me to call the dentist tomorrow at six" puts a reminder on your
phone: an event of five minutes, "Reminder: call the dentist", with an alert at its start,
on a Google calendar you choose. The phone raises the alert by itself, wherever you are; the
assistant says nothing later.

**This is the only thing in the package that writes to an account of yours.** It is off until
you turn it on.

**Turn it on.**

1. Connect Google Calendar in your Claude account ([Calendar](#calendar)).
2. In Google Calendar, make a calendar for the reminders ("Reminders", say), so that they
   stay apart from your own events. Its ID is under **Settings and sharing**, in the
   **Integrate calendar** section.
3. On your phone, show that calendar in the Google Calendar app and allow its notifications.
4. Name it in `calendars.json`, in the `planner/` folder of the data folder:

   ```json
   {"reminders": {"id": "<the calendar ID>"}}
   ```

   The same file may also choose the calendars that are read
   (`{"calendars": [...], "reminders": {...}}`).

To turn it off, remove `reminders` from the file. Neither needs a restart.

**Check it.** `python -m assistant_server.services` shows `reminders  set up`. While they are
off it says which file to write.

**How it is limited.** Claude decides that a reminder is wanted, what it says and when it is;
it never has a tool that writes. Nothing is written while an answer is being prepared. When
the answer is settled, the package builds the event itself and starts a second, small Claude
process whose only tool is "create event". A guard checks that call before it is made, and
lets it through once, and only with exactly the arguments the package built: that calendar,
that title, that time, one alert, no guests, no repeat, no meeting link, at most a year ahead.
If the calendar does not confirm the event, the assistant says it could not do it.
[`SECURITY.md`](../SECURITY.md) has the details.

**What goes where.** The reminder's words and time go to Claude, like every request, and from
there to Google through the Google Calendar connector of your Claude account.

**Limits.** Reminders can only be added: change or delete one in your calendar. Anyone who can
speak to the assistant can add one, and it goes to your phone whoever asks. The time is the
computer's local time: the calendar and the computer should be in the same timezone. The
reply waits for the calendar, about 5 seconds.

## Music

**What it gives.** The assistant finds music on Spotify and asks the device to play it.
Your device does the playing. The package plays nothing by itself.

**Set it up.**

1. On claude.ai, open **Settings**, then **Connectors**.
2. Find **Spotify** and choose **Connect**. Sign in to Spotify and allow access.
3. Use a device that can play (see below).
4. Restart the assistant.

**A device that can play.** A device declares the music actions it can carry out, and the
assistant offers music only to a device that declared `music.play_uri`. The actions are in
`assistant_server.services.music.ACTIONS`: play a Spotify uri, pause, resume, next track,
volume. A device can declare any of them, and must carry out the ones it declares:

```python
from assistant_server.services.music import ACTIONS

session = DeviceSession(assistant, play=speaker.write, actions=ACTIONS, perform=my_player)
```

- **`python -m assistant_server`** and **the computer example**
  (`python -m assistant_server.examples.computer`) can play. They declare `music.play_uri`
  and open what was found in the **Spotify app**, through the system's opener (`xdg-open`
  on Linux, `open` on macOS): `services.music.PLAY_ACTION` and `play_on_this_computer`.
  Install the Spotify desktop app and sign in to it. Without the app nothing opens Spotify
  links, and playing fails.

**Check it.** `python -m assistant_server.services` shows `music  set up`. Music is then
offered on devices that declare `music.play_uri`.

**What goes where.** What you asked for goes to Claude, and Claude's search goes to Spotify
through the Spotify connector of your Claude account. Playback is between your device and
Spotify.

**Limits.**

- **Spotify withholds some music from this search for licensing reasons.** For those
  requests the search finds covers or playlists, not the original. In one test of ten
  common requests, six found the song or album asked for and four did not (among them
  well-known pop songs and songs from children's films). When what you asked for is not
  found, the assistant says so and offers what came closest. It does not play a cover as
  if it were the original.
- The assistant can play only what this request's own search found.
- The search cannot make playlists or change your library: those tools are switched off.
- Whether Spotify starts playing at once when the app opens a link depends on the app.

## Travel times (Google Maps key)

**What it gives.** Journeys between two places: by public transport (when to leave and
arrive, the lines, the fare), and how long by car, by bicycle and on foot, each with when
to leave. With your calendar connected, "When do I need to leave for my next appointment?"
uses both.

**Set it up.** Travel times use Google Maps Platform with your own key. Google asks for a
billing account. Home use usually stays within Google's monthly free usage: each question
makes four requests (one per way of travelling). See Google's own pricing page for the
current terms.

1. Go to the Google Cloud console (console.cloud.google.com) and create a project, or pick
   one.
2. Set up billing for the project, if Google asks.
3. Open **APIs & Services**, then **Library**. Search for **Routes API** and choose
   **Enable**.
4. Open **APIs & Services**, then **Credentials**. Choose **Create credentials**, then
   **API key**.
5. Restrict the key: under **API restrictions**, allow only the **Routes API**.
6. Save the key as one line in a file called `google-maps.key` in the `planner/` folder of
   the data folder, readable only by you:

   ```bash
   cd "$ASSISTANT_SERVER_DATA"                  # or the data folder you use
   mkdir -p planner
   printf '%s\n' 'YOUR-KEY' > planner/google-maps.key
   chmod 600 planner/google-maps.key
   ```

   Instead of the file, you can set the `GOOGLE_MAPS_API_KEY` environment variable for the
   assistant.
7. Restart the assistant.

**Check it.** `python -m assistant_server.services` shows `travel  set up`. It prints
where the key was found, never the key itself.

**What goes where.** The two places and the time in your request go from this computer to
Google (routes.googleapis.com) with your key. The journeys Google returns go to Claude to
make the answer. Nothing is stored. The key is never logged, printed, or put in an answer
or an error message.

**Limits.**

- Fares are given only in pounds (GBP). Elsewhere the journeys come without a fare.
- A way of travelling Google cannot work out is left out, never estimated.
- Times are in this computer's timezone, or `ASSISTANT_SERVER_TIMEZONE` when it is set.

## A service of your own

A service is a feature (`assistant_server.features.Feature`) that reads for the planner. It
says whether it is there (`ready`), what the planner is told about it (`note`), and the
sentence to say when it is not set up (`needs`, `missing`). It reads in one of two ways:

- through a connector of your Claude account: its name (`connector`), the tools the planner
  may call (`reads`) and those that change something (`writes`, refused);
- through tools of your own (`tools`, the declarations; `call`, the code). They run in a
  process of their own, which imports the class by its module's name and builds it without
  arguments: put it in a module, not in the script you start.

```python
# ferry.py
from assistant_server import Feature

class Ferry(Feature):
    name = "ferry"
    title = "Ferry times"
    needs = "ferry crossings"
    missing = "Ferry times aren't set up yet: add the ferry key to the data folder."
    tools = (
        {
            "name": "next_ferry",
            "description": "When the next ferry leaves a port.",
            "inputSchema": {"type": "object", "properties": {"port": {"type": "string"}}},
        },
    )

    def ready(self, setup):
        return (setup.config.planner / "ferry.key").exists()

    def note(self, setup):
        return "\nFerry: mcp__services__next_ferry says when the next ferry leaves a port."

    def call(self, tool, arguments, setup):
        return {"next": "09:10"}  # ask the ferry company here
```

`Assistant(features=[*services(), Ferry()])` adds it. The planner answers from what its tools
returned; `finish` can refuse a plan that does not (`services/music.py` does).
