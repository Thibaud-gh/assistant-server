# Replace a default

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
    features=[...],  # what it can do beyond talking (default: services())
)
```

## The defaults

- **planner**: the Claude CLI planner (`planner.claude_cli.ClaudeCLIPlanner`, Sonnet at
  medium effort); its optional hooks are in `Assistant`'s class docstring.
- **asr**: the recognisers Qwen3-ASR and Nemotron on the GPU (`asr.recognisers.Recognisers`).
- **tts**: the voice Breeze TTS 2 on the GPU (`tts.breeze.BreezeVoice`; [`voices.md`](voices.md)).
- **memory** and **skills**: memories, preferences and saved skills in the data folder.
- **rules**: the built-in rules answer thanks, "say that again" and the time.
- **features**: the calendar, reminders, travel times and music of your own accounts
  ([`services.md`](services.md)). `features=[*services(), Lamp()]` adds one of your own (the
  README's "Add a feature"), `features=[]` leaves them all out. A planner of your own is given
  the list as its `features`, when it has that attribute.

When a default cannot be built, the error says what to run: a model to download, the
`claude` command to install or sign in, or no GPU (then pass `asr=`).

## A rule of your own

A rule is an answer rule like this one, or any object with `classify(text, state) ->
Decision` for a device command said in full:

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

## The judges

Two judges are on by default: whether more speech after a pause changes the request being
planned, and, on a device that can pause its speaker, whether speech over a reply is meant
for the assistant. Each question is a small request through the `claude` command, asked
only when there is something to judge; a judge that cannot run changes nothing. Their model
is `assistant.judge_model`, as the `claude` command names it (`sonnet` by default). To turn
them off: `assistant.resume_judge = False` and `assistant.barge_pause = False`
([`how-it-works.md`](how-it-works.md)).
