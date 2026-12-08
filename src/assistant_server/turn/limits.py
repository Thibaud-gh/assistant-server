"""How long a turn waits for things: every time limit of the turn in one place.

The turn's modules read these as `limits.NAME` when they need them, so a test can
patch one here (`mock.patch.object(limits, "SETTLE_S", 0.3)`) and every module sees it.
"""

# An answer a rule gives is spoken at once. For this long after the end-of-speech
# proposal the request may still continue: more speech cuts the answer and the
# whole sentence is planned again, and actions that create something wait.
# (In a replayed recording the speaker went on 0.5 s after the proposal and the
# playback-time rule noticed it 1.2 s later, 1.53 s after the proposal.)
SETTLE_S = 2.0
# While the detectors are weighing something that may be the speaker going on,
# the request stays unsettled this much longer, up to SETTLE_MAX_S in all.
CANDIDATE_HOLD_S = 1.0
SETTLE_MAX_S = 4.0
# The device's state is read when the end of speech is proposed; a plan started
# within this time uses that reading instead of asking again (about 65 ms).
STATE_FRESH_S = 2.0
# The streaming second recogniser trails speech by up to ~0.4 s. A plan starts
# without waiting for it and is restarted if, within this window after the
# end-of-speech proposal, it turns out to have heard something else.
SECOND_WINDOW_S = 1.5
# The streaming recogniser's text counts once it has stopped changing for this
# long (or is final). While it is still catching up, each partial text differs
# from the last: counted at once, that restarted the plan two or three times per
# request and answers took 4 to 7 s.
SECOND_STABLE_S = 0.25
# A ready plan asks the recogniser to confirm the words up to the end of speech
# (`SpeculativeTurn._ready`); its answer usually takes 0.1 to 0.6 s. When it takes
# longer the turn goes on without it: the plan answers if the last hearing is its
# words, otherwise the failure notice is said (on a computer short of memory it
# once took about 3 s, and without this limit the turn ended in silence).
READY_CHECK_S = 2.0
# More speech is noticed some time after it began (longer while the reply is
# playing), so speech noticed up to this long after the request settled still
# continues the same sentence. Later than that it interrupts the reply.
CARRY_GRACE_S = 1.0
# How long a cut-short request stays available to the turn that continues it.
CARRY_MAX_AGE_S = 4.0
# After a reply the device keeps listening this long: speech from the same voice
# starts a new request without the wake word.
FOLLOW_UP_MS = 3000
# The skill builder is a back-and-forth: until it ends or this much silence. So is an
# interactive skill while it is open (a quiz). Any other saved skill that is open or
# was talked about keeps the ordinary window.
BUILDER_QUIET_MS = 15000
# A ready plan for a transcript that stops mid-sentence (text.ends_unfinished) is not
# committed until this long after the end-of-speech proposal, so a speaker who goes on
# is heard as going on, not as interrupting the answer.
UNFINISHED_HOLD_S = 2.0
