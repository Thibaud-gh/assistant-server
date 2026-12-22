# The voice

The assistant speaks through one voice, `Assistant(tts=...)`: anything with
`chunks(text, cancel, ...)` that yields int16 audio at 16 kHz (`assistant_server.tts`). The
package's is Breeze TTS 2 on the GPU (`tts.breeze.BreezeVoice`, downloaded with the other
models: 7.7 GB), speaking as Young Velvet, a voice designed from a description, with
delivery styles, laughs and sighs. Its weights and the audio they make are for research and
non-commercial use only.

Breeze TTS 2 (BreezeBlue) makes speech from text and a description of the speaker: who they
are and how they speak. It runs in a worker process of its own, started with the same Python,
so that its GPU memory is its own and goes when it ends. Beside the recognisers it takes
turns on the GPU: they wait while it speaks and it waits while they listen
(`BreezeVoice.share_gpu`, which `Assistant.prepare()` calls). By default its weights stay
on the GPU (`resident=True`: its process takes 3,941 MiB of the card, of which PyTorch
reserved 3,540 MiB at its peak beside both recognisers on a 12 GB card); `resident=False`
moves what can move to the CPU while the recognisers work, for a smaller card, at about
0.3 s more before each reply's first sound.

Its inference code is carried in the package (`tts/breeze/third_party/`, Apache-2.0,
adapted from transformers 4.57 to transformers 5 so that it shares the recognisers'
environment: `NOTICE`); the weights are downloaded from the publisher.

### How Young Velvet was made

A description alone gives a voice that drifts: the same description in another style, or
even with other words, can sound like someone else. So a designed voice is two things
(`tts/breeze/voices/young-velvet/`):

1. **The description** (`voice.json`), written by us: "A young adult American woman in her
   mid-twenties with a smooth, warm voice in a comfortable middle register, ..."
2. **A reference clip** of it (`reference.wav`, with its exact words in `reference.json`):
   the model spoke one fixed sentence from the description alone, with seed 42 and guidance
   4, and that clip was kept. From then on every reply gives the model the description *and*
   the clip, so it is the same person in every style and from one sentence to the next.

The clip is the model's own output, shared under the model's terms (research and
non-commercial use only; `NOTICE.md` beside it), so that every install speaks with the same
voice. Every reply starts from the same seed, so the same text in the same style is the same
speech.

### Design your own

```bash
python -m assistant_server.tts.breeze design aurora "An adult British man in his fifties with a deep, calm, slightly gravelly voice. Unhurried and kind, with a dry wit and clear diction."
```

This makes `voices/aurora/` in the data folder with the same recipe: the description, and a
reference clip the model speaks from it (Young Velvet's sentence, seed 42, guidance 4). The
first sentence of the description should say who speaks; the rest, how. Listen to the clip
(`reference.wav`); if you do not like it, change the description, remove the folder and run
it again. Describe a voice, not a person: the model's licence forbids imitating a real
person's voice without their consent.

A clip you already have makes a voice too: about ten seconds of one speaker, as a WAV file,
with its exact words.

```bash
python -m assistant_server.tts.breeze add robot clip.wav "The exact words of the clip." --gain 6
```

Such a voice is the clip alone, and in a style the clip with the style's words; `--description`
gives it a description as well. `--gain` is one gain for all its styles, in decibels, for a
voice that comes out quiet.

### Choose the voice

```bash
python -m assistant_server.tts.breeze list
python -m assistant_server.tts.breeze use aurora
```

The voice in use is named in `voices/active.json`, read again before every reply: a running
assistant changes voice at its next reply, without a restart. A voice that cannot be used (its
clip is gone, a slip in its file) does not silence the assistant: Young Velvet speaks, and the
worker's log says why. To give a program one voice of its own, whatever that file says:

```python
from assistant_server import Assistant, config
from assistant_server.tts.breeze import BreezeVoice

Assistant(tts=BreezeVoice(voice=config.current().voices / "aurora"))
```

### Files

A voice is a folder in the data folder's `voices/`, which you can also write by hand
(`tts/voices.py`): `voice.json` (`description`, `gain_db`, both optional), `reference.wav` and
`reference.json` (`{"text": the clip's exact words}`).

A name the voices say wrongly can be spelled for them in `voices/spoken-spellings.json`, for
example `{"Siobhan": "Shivawn"}`: whole words, case as written. Only what is heard changes; the
screen keeps the written form.

## Styles

When the voice can perform styles (`styles` on the voice), the planner chooses one for each
reply, `plan["voice"]`: `normal` (the voice as described), `excited`, `cheeky`, `sarcastic`,
`whisper`, `sad`, `serious` or `dramatic` (`tts/styles.py`). It is told to pick one when it
suits the moment or when asked ("say it sarcastically", "whisper it"), to keep a manner asked
for until the subject changes, and that it may write a vocal sound into the speech where it
would naturally happen: `(laugh)`, `(sigh)`, `(clears throat)` or `(cough)`, at most two.

A style changes the description, not the speaker: the description's first sentence stays and
the style's own words replace the rest ("She whispers: very quiet, breathy and secretive,
..."), with the reference clip as always. The failure notice ("Sorry, something went wrong")
is always said in the usual voice.

Vocal events are for the voice only: the words shown on a screen or printed by the local
command leave them out, and a voice without styles is given the text without them
(`Assistant.unstyled`).
