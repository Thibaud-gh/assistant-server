# How it works

A device does two things: it starts a turn (its wake word, or a button) and streams its
microphone. The server decides everything else from the audio: when the request is
finished, whether the person went on after a pause, whether speech over the reply was meant
for the assistant, and what to ignore. It starts planning before the person has finished,
so the answer is often ready by the time they have.

This page shows the two mechanisms behind that on one invented request: "What's the
weather… in Paris tomorrow?", with a pause to think in the middle, then "And on Sunday?"
said over the reply.

## 1. End of speech and resume

![End of speech and resume: one request on a time axis, with a lane for each detector](figures/end-of-speech.svg)

- Several detectors hear the same audio. The speech detector (TEN VAD) marks voiced audio
  every 32 ms, an end-of-turn model judges whether the speech sounds finished, and two
  recognisers turn it into words: Qwen3-ASR gives the words to plan from, and Nemotron
  streams words as they come, as evidence that the person is still talking.
- At each pause the server may **propose** an end (1). A proposal is not final: listening
  goes on, and a plan may start at once.
- **With a device score** (`device_score_weight` above 0, and `session.device_score(sample, p)`
  from a device that has its own end-of-speech detector), the end is proposed when a weighted
  mean of the silence, the end-of-turn model (smart-turn) and the device's score is high
  enough. **Without one**, a small learned model decides from the streaming end-of-turn
  model's score (one every 20 ms), the silence, loudness and a voice check of the latest
  sound. Either way, 2 s of silence always proposes an end.
- A request in which nobody says anything for its first 8 s ends in silence (a button pressed
  by mistake). One that never seems to end is closed after 61 s and answered on what was heard.
- When more speech follows a proposed end (2), the resume rule merges the device's score
  (or, without one, the server's own measure of a speech onset), how long the new sound is
  voiced and the streaming recogniser's new words, and asks the speaker model whether it is
  the voice of the request or of an enrolled person. When both are enough, the request is
  reopened and heard as one sentence. The rule asks for more the longer the pause has lasted,
  and more again once the answer is committed.
- If a plan had already started, a judge (a small, separate Claude call) is asked at the next
  end (3), or after 3 s of sound with no end, whether the new words change the request:
  "continue" plans the longer request, "ignore" keeps the first plan (the same request said
  again, a "please", someone else talking). A judge that fails, or is later than 4 s, changes
  nothing: the longer request is planned.
- The answer is committed when the recogniser confirms the words (4). The server still
  listens: on a device that cancels its own echo, speech over the reply in the person's voice,
  and not like the assistant's own, pauses the reply (5). That speech is heard as a request of
  its own, and a second judge, asked at its end of speech, decides (6): "ignore" resumes the
  reply where it paused, "continue" stops it and answers the new request. A failed or late
  judge counts as "continue", and a reply is never held for more than 8 s.
- After a reply the device listens for 3 more seconds: the same voice can start a new request
  without the wake word. A device can switch this off while the people near it are talking to
  someone else, for example during a call on its screen (`listens_after_reply` on its session).
- Both judges are on by default. Each question goes to a `claude` process of its own
  (Sonnet, low effort), started ahead so that it is ready: a question is a request on your
  Claude account, made only when there is something to judge. Where a judge cannot run (no
  `claude` command, a process that fails or answers late) the turn goes on as described
  above: "continue". Pausing also needs a device that can pause its speaker (`pause=`,
  `resume=` and `echo_cancelled=True`), and, while the reply is still being made, a voice that
  stays on the GPU beside the recognisers (the default does); otherwise speech over the reply
  cuts it.
  To turn them off, set `assistant.resume_judge = False` (a resume then drops the plan in
  progress) and `assistant.barge_pause = False` (speech over the reply then cuts it).
  Tests give stand-ins instead (`assistant.judge_factory`, `assistant.barge_judge_factory`,
  `assistant_server.testing.Judge`).

### Where it lives in the code

- [`endpoint/speech.py`](../src/assistant_server/endpoint/speech.py): one capture's end
  proposals and resume, on its own thread.
- [`endpoint/ends.py`](../src/assistant_server/endpoint/ends.py): what a decider of the end
  of speech does, and the one for a device's score.
- [`endpoint/naming.py`](../src/assistant_server/endpoint/naming.py): whose voice it is, and
  whether new speech is the same person's.
- [`endpoint/rules.py`](../src/assistant_server/endpoint/rules.py): the end rule with a
  device score, and the resume rule.
- [`endpoint/free.py`](../src/assistant_server/endpoint/free.py): the learned end and the
  server's own onset measure, used without a device score.
- [`endpoint/device.py`](../src/assistant_server/endpoint/device.py): the device's score.
- [`endpoint/turn_models.py`](../src/assistant_server/endpoint/turn_models.py) and
  [`endpoint/streaming_turn.py`](../src/assistant_server/endpoint/streaming_turn.py): the
  speech detector, the end-of-turn models and the speaker model.
- [`judges/resume.py`](../src/assistant_server/judges/resume.py) and
  [`judges/barge.py`](../src/assistant_server/judges/barge.py): the two judges, their
  questions and their rules; [`turn/judging.py`](../src/assistant_server/turn/judging.py):
  when the first is asked; [`session/engine.py`](../src/assistant_server/session/engine.py):
  the pause over a reply.

## 2. Claude sessions: warm, speculative, judged, in parallel

![Claude sessions: planner processes, saved sessions, judges and the gate on a time axis](figures/planner-sessions.svg)

- When listening starts, two `claude` processes start at once, so the command's start-up and
  its tool connections happen while the person speaks.
- Each is a fork (`claude --resume <session> --fork-session`) of a saved session: the
  conversation's, which holds the earlier turns, or the core's, which holds the stable
  context (instructions, memories, preferences, the list of saved skills). Both are read from
  the prompt cache instead of being written again.
- At the first proposed end the words so far go to the rules, then to a waiting process:
  plan 1 is made behind a closed gate, so nothing is carried out or said.
- The person goes on: plan 1 is set aside, not cancelled. At the next end, process 2 plans the
  whole request while the resume judge, whose own process started with plan 1, says whether
  the new words change it. They do, so plan 1 is dropped; had it said "ignore", plan 1 would
  have answered at once.
- A plan is committed only when the recogniser confirms the words it was made from. Then the
  gate opens: the actions are carried out and the reply is spoken.
- The committed answer's session becomes the conversation's: the next request forks from it,
  and the process kept ready is forked again from it.
- The barge-in judge's process starts with the reply, so it is ready if someone speaks over
  it.
- A rule answers with no model at all ("What time is it?"): its answer is spoken at once, and
  for 2 s more speech still continues the request.
- Kept: one core per planner set-up, made again by code when the stable context changes; the
  conversation's session (after 10 turns or 10 minutes, the next request starts from the core
  again); an answer not yet used, for 60 s. Everything else is deleted once no process uses
  it, and unused processes end 6 s after the turn.

### Where it lives in the code

- [`planner/claude_cli.py`](../src/assistant_server/planner/claude_cli.py): the processes
  started when listening starts, one request each, and the core sessions.
- [`planner/sessions.py`](../src/assistant_server/planner/sessions.py): which session each
  process forks from, and when each saved session is deleted.
- [`turn/speculative.py`](../src/assistant_server/turn/speculative.py): a plan at each
  proposed end, behind a closed gate, replaced while the person goes on.
- [`turn/confirmation.py`](../src/assistant_server/turn/confirmation.py): when a plan is
  committed; [`turn/judging.py`](../src/assistant_server/turn/judging.py): a plan set aside
  while the judge decides; [`turn/carry.py`](../src/assistant_server/turn/carry.py): a
  request cut short and continued as one sentence.
- [`judges/`](../src/assistant_server/judges/): the judges' own processes;
  [`rules/`](../src/assistant_server/rules/): the rules tried before the planner.

## How well it works

Measured by the authors on recorded requests from one household, which are not part of this
repository, with a smart speaker that has hardware echo cancellation and its own
end-of-speech detector. The benchmarks replay evidence collected from each recording with the
package's CPU models through the rules as they run.

- **End of speech, with the device's score: 582 of 668 requests right.** Right means no end
  was proposed in the middle of the request without the resume rule reopening it, and the
  request was closed within 1.2 s of the moment the person finished. That moment was labelled
  by a person in 92 recordings and derived from the detectors and the second recogniser's
  words in the other 576.
- **End of speech without a device score: 573 of 652 right**, by the same measure, on the
  same recordings (16 lack the evidence this set-up needs).
- **Resume: 215 of 251 recorded pauses right.** Each is a pause after a proposed end and
  the sound that followed it; right means the rule reopened the request when the person went
  on, and did not when they had not (another voice, background talk, the assistant's own
  reply). 189 of the expected outcomes were set by a person (labels, reviews, pinned
  incidents) or by a scripted recording; the other 62 are a guess from the second
  recogniser's words.

Two timings, measured with Sonnet through the `claude` command (times of one part, not of a
whole answer):

- **Saved sessions.** Eight related requests, three rounds, medians of requests 2 to 8, each
  process started 1.5 s before its request: the first token came after 1.48 s from a fork of the conversation,
  1.54 s from a fork of the core and 1.57 s from a fresh process; the whole plan took 1.57,
  1.64 and 1.71 s.
- **Starting ahead.** One fixed question to the resume judge (Sonnet, low effort), eight
  rounds each: a verdict took 1.07 to 1.17 s (median) from a process started 1 to 5 s before,
  and 1.47 s when the process was started at the same moment as the question.
