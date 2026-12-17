"""DoorWatch: continuous clean-video recording in rotating segments."""

from datetime import datetime, timedelta
from pathlib import Path

import cv2

SEGMENT_SECONDS = 60  # short for testing; raise to 300 for real use
RECORD_FPS = 10
RECORD_WIDTH = 1280
RECORD_HEIGHT = 720


class SegmentRecorder:
    def __init__(self, output_dir: Path, session_start_wall: datetime) -> None:
        self.output_dir = output_dir
        self.session_start_wall = session_start_wall
        self.segments: list[dict] = []  # {filename, start_seconds}
        self._writer: cv2.VideoWriter | None = None
        self._segment_start = 0.0
        self._next_write_at = 0.0
        self.codec = None

    def _open_segment(self, elapsed: float) -> None:
        start_wall = self.session_start_wall + timedelta(seconds=elapsed)
        filename = start_wall.strftime("segment_%Y%m%d-%H%M%S.mp4")
        path = self.output_dir / filename
        for codec in ("avc1", "H264", "mp4v"):
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*codec),
                RECORD_FPS,
                (RECORD_WIDTH, RECORD_HEIGHT),
            )
            if writer.isOpened():
                self._writer = writer
                self.codec = codec
                break
            writer.release()
        else:
            raise RuntimeError("Could not open a video writer with any codec.")
        self._segment_start = elapsed
        self.segments.append({"filename": filename, "start_seconds": elapsed})
        print(f"Recording segment {filename} (codec {self.codec})")

    def write(self, frame, elapsed: float) -> None:
        if self._writer is None or elapsed - self._segment_start >= SEGMENT_SECONDS:
            self.close()
            self._open_segment(elapsed)
            self._next_write_at = elapsed
        if elapsed < self._next_write_at:
            return
        resized = cv2.resize(frame, (RECORD_WIDTH, RECORD_HEIGHT))
        self._writer.write(resized)
        self._next_write_at += 1.0 / RECORD_FPS
        if self._next_write_at < elapsed:  # fell behind; do not burst
            self._next_write_at = elapsed + 1.0 / RECORD_FPS

    def locate(self, elapsed: float) -> dict | None:
        """Which segment file contains this second, and at what offset."""
        found = None
        for segment in self.segments:
            if segment["start_seconds"] <= elapsed:
                found = segment
            else:
                break
        if found is None:
            return None
        return {
            "segment": found["filename"],
            "offset_seconds": round(elapsed - found["start_seconds"], 2),
        }

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None