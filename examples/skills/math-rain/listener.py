"""Math Rain's listener: what it takes from what is heard while the game is open.

A listener is one function, hear(hearing). The assistant calls it for every hearing of a
request while the skill is open, often several times a second while the person speaks.
Return None and the request goes the usual way (to the rules and the planner: "new game",
"close it", a question). Return a value and it goes to the page at once
(Assistant.onHeard(value, words)); the request then ends in silence and the device keeps
listening. One value per request.

This file is trusted code: it runs inside the assistant. Only you install it, from the
command line (install --listener); the voice builder and the planner never write one.

Math Rain needs nothing more than the package's built-in numbers listener, so this one
hands each hearing to it. Replace the body with your own rule for another game.
"""

from assistant_server.skills.listeners import numbers


def hear(hearing):
    # What a hearing tells you:
    #   hearing.text     the words heard so far ("Sixteen", "Twenty th", "Start a new game.")
    #   hearing.model    which recogniser heard them
    #   hearing.primary  True for the main recogniser: more accurate, but its text between
    #                    ends of speech is redone every second ("Fifty." may become "Fifteen.")
    #   hearing.at_end   a main-recogniser hearing at a proposed end of speech
    #   hearing.final    the recogniser's last word on this request
    #   hearing.ms       how far into the request's audio this hearing reaches
    #   hearing.data     the skill's data as saved (score, lives, best...)
    #   hearing.speaker  the speaker's name when the voice was recognised, else None
    #
    # The built-in rule: a number among the first two words, from the main recogniser at an
    # end of speech, or from the streaming one once it cannot grow ("twenty" waits for
    # "twenty three"; "sixteen" goes at once). Judging it right or wrong is the page's job.
    return numbers(hearing)
