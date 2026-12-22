"""What an adapter with its own wire may count on in the engine (session.adapter.DeviceAdapter,
docs/devices.md): renaming one of these breaks devices this package does not know of."""

import unittest

from assistant_server.session import TurnEngine

# The device's signals, given to the engine one at a time under packet_lock.
SIGNALS = """start_turn wake_audio accepts_audio feed_frame capture_ended turn_cancelled playback_done
    listening_offered monitor_ended handoff_rejected pause_answered resume_rejected close_turns""".split()
# What an adapter may answer in its own way.
HOOKS = """config adapter endpoint_classes endpoint_playback endpoint_words carried_end people demo_people
    assistant_voice assistant_heard speaker_shown voice_hint interaction_update claim_capture
    capture_claimed capture_finished new_capture captured barge_in_allowed new_barge_judge""".split()
# What it reads.
STATE = """packet_lock lock closed session asr_owner reply_owner monitor_owner capture capture_continuity
    recording recording_origin endpoint_offset turn_endpoint brain_turn capture_source connection_id
    interaction_store custom_skill_store playback LEAD_IN""".split()
# What it sets: its abilities, its state and actions, and where its detector heard speech.
SET = """can_pause_playback echo_cancellation device_weight closes_window gateway DEMO_WINDOW_SPEAKER
    device_speech_begin device_speech_end""".split()


class SeamTests(unittest.TestCase):
    def test_the_engine_keeps_the_names_adapters_use(self):
        engine = TurnEngine(object())
        missing = [name for name in SIGNALS + HOOKS + STATE + SET if not hasattr(engine, name)]
        self.assertEqual(missing, [])

    def test_an_adapter_that_is_the_engine_itself_starts_with_init_state(self):
        class Device(TurnEngine):
            def __init__(self):
                self._init_state(print, None, None, None)

        engine = Device()
        missing = [name for name in STATE + SET if name != "adapter" and not hasattr(engine, name)]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
