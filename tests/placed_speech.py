"""Test helper: speech placed in a SpeechEndpoint's audio, where its chosen chunks point."""

import numpy as np

from assistant_server import voice_profile


def place(endpoint, pieces, gap=0):
    """Write `pieces` (int16 chunks) into the endpoint's audio after what it holds, `gap`
    samples of quiet first, and return their positions (start, stop, stretch), as the
    endpoint notes chosen chunks."""
    positions, at = [], endpoint.count + gap
    for piece in pieces:
        endpoint.audio[at : at + len(piece)] = piece
        positions.append((at, at + len(piece), endpoint.naming.stretch))
        at += len(piece)
    endpoint.count = at
    return positions


def heard(pieces):
    """Speech handed on from a turn before (SpeechEndpoint.heard()): `pieces`, all speech."""
    return voice_profile.Speech.whole(np.concatenate(pieces)) if pieces else None
