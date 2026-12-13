# Math Rain: an example skill written by hand

A speaking maths game for a device with a screen. A snowball with a sum falls; say the
answer before it lands. A right answer scores, a wrong one or silence costs one of three
lives, and the best score is kept between games. It is not installed by default.

| File | What it is |
| --- | --- |
| `page.html` | the game: sums, the fall, judging, lives, and its screen |
| `build.py` | writes `math-rain.json` from the page (run it after changing the page) |
| `math-rain.json` | the skill as installed: name, triggers, instructions for the planner, page, data, one action, `hears`, `lines` |
| `listener.py` | what the skill takes from what is heard: here, the package's numbers rule |

Install it, then say "play math rain":

```sh
python -m assistant_server.skills install examples/skills/math-rain/math-rain.json \
    --listener examples/skills/math-rain/listener.py --keep best
```

`--keep best` carries the best score over when you install a new version. Without
`--listener`, `"hears": ["numbers"]` in the JSON gives it the same built-in rule.

The spoken lines ("Great!", "No, it's seven.") are words only: your device makes them in
the assistant's voice and plays them when the page calls `Assistant.say(name)`. A device
that cannot returns false, and the game pauses a moment in silence instead.

How it is put together, and how to write your own: "Write your own skill" in the
[README](../../../README.md#write-your-own-skill).
