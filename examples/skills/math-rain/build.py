#!/usr/bin/env python3
"""Write math-rain.json, the Math Rain skill, from page.html beside it.

The page runs the whole game: it draws the sums, hears the answers (Assistant.onHeard),
judges them, keeps the score and plays a short line for right or wrong (Assistant.say).
The planner only starts a game. Run this after changing the page, then install:

  python examples/skills/math-rain/build.py
  python -m assistant_server.skills install examples/skills/math-rain/math-rain.json \\
      --listener examples/skills/math-rain/listener.py --keep best
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()
# The page picks one of these after a right answer (its CHEERS), never the same twice running.
CHEERS = {
    "well_done": "Well done!",
    "great": "Great!",
    "correct": "Correct!",
    "brilliant": "Brilliant!",
    "spot_on": "Spot on!",
}
# The skill's one action, run in the sandbox: a new game keeps the best score.
NEW_GAME = """def run(data, args):
    data['score'] = 0
    data['lives'] = 3
    data['over'] = False
    data['n'] = int(data.get('n') or 0) + 1
    return data"""
INSTRUCTIONS = (
    "A maths game. The screen runs it by itself: it drops sums, hears the spoken answers, "
    "judges and scores them and says right or wrong. Never answer, judge or read out a sum "
    "yourself, and never change the score. data={score,lives,best,over,n}: the last game's "
    "score, lives left, the best score, whether the game is over, and the game number. To play "
    "(the game opened to play, 'new game', 'again', 'play again', a yes after game over) use "
    "the new_game action and say one short cheerful line. When asked, say the score or the best "
    "from data. Anything else said during the game: answer briefly as usual."
)


def skill():
    lines = dict(CHEERS)
    lines.update({"no_%d" % n: "No, it's %s." % word for n, word in enumerate(WORDS)})
    return {
        "name": "Math Rain",
        "description": "A speaking maths game: a snowball with a sum falls, say the answer before it lands.",
        "triggers": ["math rain", "math game", "maths game", "play math rain"],
        "instructions": INSTRUCTIONS,
        "html": (HERE / "page.html").read_text(),
        "interactive": True,
        "data": {"score": 0, "lives": 3, "best": 0, "over": True, "n": 0},
        "actions": [
            {
                "name": "new_game",
                "description": "Start a new game: three lives, score zero, the best score kept",
                "arguments": [],
                "example": {},
                "code": NEW_GAME,
            }
        ],
        # Without listener.py, this gives the skill the same built-in numbers listener.
        "hears": ["numbers"],
        "lines": lines,
    }


if __name__ == "__main__":
    (HERE / "math-rain.json").write_text(json.dumps(skill(), indent=1, ensure_ascii=False) + "\n")
    print("Wrote", HERE / "math-rain.json")
