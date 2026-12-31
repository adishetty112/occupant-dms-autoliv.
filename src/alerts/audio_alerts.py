"""Non-blocking audio feedback for daydreaming escalation.

Windows uses standard-library winsound. Linux/macOS use a system WAV player
(aplay, paplay, or afplay). If no playback backend exists, visual/log alerts
continue without crashing the DMS.
"""
from __future__ import annotations

import logging
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path


class AudioAlertPlayer:
    SAMPLE_RATE = 22050

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.log = logger or logging.getLogger(__name__)
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    @staticmethod
    def pattern_for_occurrence(occurrence: int) -> tuple[list[tuple[float, float, float]], float]:
        occurrence = int(occurrence)
        if occurrence == 1:
            return ([(920.0, 0.16, 0.50)] * 3, 0.14)
        if occurrence == 2:
            # Higher PCM amplitude makes this beep louder at the same output volume.
            return ([(760.0, 0.62, 0.95)], 0.0)
        if occurrence >= 3:
            return ([(640.0, 0.34, 1.0)] * 3, 0.12)
        raise ValueError("occurrence must be >= 1")

    @classmethod
    def write_wav(cls, path: str | Path, occurrence: int) -> float:
        segments, gap_seconds = cls.pattern_for_occurrence(occurrence)
        frame_count = 0
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(cls.SAMPLE_RATE)
            for index, (frequency, duration, amplitude) in enumerate(segments):
                samples = int(cls.SAMPLE_RATE * duration)
                buffer = bytearray()
                fade_samples = max(1, int(cls.SAMPLE_RATE * 0.008))
                for sample_index in range(samples):
                    fade_in = min(1.0, sample_index / fade_samples)
                    fade_out = min(1.0, (samples - sample_index - 1) / fade_samples)
                    envelope = min(fade_in, fade_out)
                    value = int(
                        32767.0 * amplitude * envelope
                        * math.sin(2.0 * math.pi * frequency * sample_index / cls.SAMPLE_RATE)
                    )
                    buffer.extend(struct.pack("<h", value))
                stream.writeframes(buffer)
                frame_count += samples
                if index < len(segments) - 1 and gap_seconds > 0:
                    silence_samples = int(cls.SAMPLE_RATE * gap_seconds)
                    stream.writeframes(b"\x00\x00" * silence_samples)
                    frame_count += silence_samples
        return frame_count / cls.SAMPLE_RATE

    def _play_file(self, path: Path) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME)
            return
        command = shutil.which("aplay") or shutil.which("paplay") or shutil.which("afplay")
        if command is None:
            raise RuntimeError("No supported system WAV player found (aplay/paplay/afplay)")
        subprocess.run(
            [command, str(path)], check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def _play_worker(self, occurrence: int) -> None:
        path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix="dms-daydream-", suffix=".wav",
                                             delete=False) as handle:
                path = Path(handle.name)
            duration = self.write_wav(path, occurrence)
            self._play_file(path)
            self.log.info("Played daydreaming occurrence %d audio (%.2fs)", occurrence, duration)
        except Exception as exc:
            self.log.warning("Daydreaming audio unavailable: %s", exc)
        finally:
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._lock.release()

    def play_daydreaming_event(self, event: dict) -> bool:
        occurrence = int(event.get("occurrence", 0))
        self.pattern_for_occurrence(occurrence)
        if not self._lock.acquire(blocking=False):
            self.log.warning("Skipping overlapping daydreaming audio event")
            return False
        self._worker = threading.Thread(
            target=self._play_worker,
            args=(occurrence,),
            name="dms-daydreaming-audio",
            daemon=True,
        )
        self._worker.start()
        return True

    def close(self) -> None:
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
