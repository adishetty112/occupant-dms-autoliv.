import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alerts.audio_alerts import AudioAlertPlayer


class DaydreamingAudioPatternTests(unittest.TestCase):
    def test_first_occurrence_is_three_short_beeps(self):
        segments, gap = AudioAlertPlayer.pattern_for_occurrence(1)
        self.assertEqual(len(segments), 3)
        self.assertTrue(all(duration < 0.2 for _, duration, _ in segments))
        self.assertGreater(gap, 0)

    def test_second_occurrence_has_higher_amplitude_than_first(self):
        first, _ = AudioAlertPlayer.pattern_for_occurrence(1)
        second, _ = AudioAlertPlayer.pattern_for_occurrence(2)
        self.assertEqual(len(second), 1)
        self.assertGreater(second[0][2], first[0][2])
        self.assertGreater(second[0][1], first[0][1])

    def test_third_occurrence_uses_critical_pattern(self):
        critical, _ = AudioAlertPlayer.pattern_for_occurrence(3)
        self.assertEqual(len(critical), 3)
        self.assertTrue(all(amplitude == 1.0 for _, _, amplitude in critical))

    def test_generated_wav_is_valid_and_has_expected_duration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "daydream.wav"
            duration = AudioAlertPlayer.write_wav(path, 1)
            with wave.open(str(path), "rb") as stream:
                self.assertEqual(stream.getnchannels(), 1)
                self.assertEqual(stream.getsampwidth(), 2)
                self.assertEqual(stream.getframerate(), AudioAlertPlayer.SAMPLE_RATE)
                self.assertAlmostEqual(stream.getnframes() / stream.getframerate(), duration)
                self.assertGreater(stream.getnframes(), 0)


if __name__ == "__main__":
    unittest.main()
