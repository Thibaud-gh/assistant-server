"""Shared desktop capture bounds. Match a device's 60 s capture limit plus frame margin."""

RATE = 16000
MAX_CAPTURE_SECONDS = 60
MAX_AUDIO_SECONDS = 61
MAX_SAMPLES = RATE * MAX_AUDIO_SECONDS
MAX_FRAMES = MAX_AUDIO_SECONDS * 50
