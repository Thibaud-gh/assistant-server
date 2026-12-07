"""Small, separate model calls that decide one question during a turn.

- `resume`: more sound reopened a request that seemed finished; does it change the
  request, or is the plan being prepared still right?
- `barge`: speech was heard over the assistant's reply, which is paused; was it meant
  for the assistant, or does the reply go on?

Both ask one fresh Claude CLI process (`resume.Judge`) one question and read a one-word
verdict. Code decides first what it can (`resume.rule`); a judge that fails or is late
changes nothing (the request goes on as it would without one).
"""
