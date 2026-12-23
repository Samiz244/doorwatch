"""DoorWatch: shared event grouping logic.

Feed it detections frame by frame with a timestamp in seconds.
It decides when events start and end using the 5-second gap rule,
and filters out types that only appeared briefly, like a false cat.
"""

GAP_SECONDS = 5.0
MIN_TYPE_FRAMES = 15
MIN_TYPE_SHARE = 0.20
TYPE_ORDER = ["person", "car", "cat", "dog"]


class EventTracker:
    def __init__(self) -> None:
        self._active: dict | None = None
        self._next_id = 1
        self._clean_snapshot_frame = None

    @property
    def is_active(self) -> bool:
        return self._active is not None

    def update(self, now_seconds: float, detections: list, annotated_frame, clean_frame=None) -> dict | None:
        """Process one frame. Returns a closed event dict, or None.

        detections is a list of (type_name, confidence) pairs.
        annotated_frame is kept as the snapshot if this frame is the
        clearest moment of the event so far.
        clean_frame is kept from that same moment when provided.
        """
        if detections:
            if self._active is None:
                self._clean_snapshot_frame = None
                self._active = {
                    "start_seconds": now_seconds,
                    "last_seen_seconds": now_seconds,
                    "type_frames": {},
                    "peak_confidence": 0.0,
                    "snapshot_frame": None,
                }
            self._active["last_seen_seconds"] = now_seconds
            for name in {name for name, _ in detections}:
                frames = self._active["type_frames"]
                frames[name] = frames.get(name, 0) + 1
            best = max(confidence for _, confidence in detections)
            if best > self._active["peak_confidence"]:
                self._active["peak_confidence"] = best
                self._active["snapshot_frame"] = annotated_frame.copy()
                self._clean_snapshot_frame = clean_frame.copy() if clean_frame is not None else None
            return None

        if (
            self._active is not None
            and now_seconds - self._active["last_seen_seconds"] > GAP_SECONDS
        ):
            return self.close()
        return None

    def close(self) -> dict | None:
        """Close the active event, if any, and return it."""
        if self._active is None:
            return None
        active = self._active
        self._active = None
        dominant = max(active["type_frames"].values(), default=0)
        min_frames = max(MIN_TYPE_FRAMES, MIN_TYPE_SHARE * dominant)
        types = [
            t for t in TYPE_ORDER if active["type_frames"].get(t, 0) >= min_frames
        ] or [t for t in TYPE_ORDER if t in active["type_frames"]]
        event = {
            "id": self._next_id,
            "types": types,
            "type_frames": active["type_frames"],
            "start_seconds": round(active["start_seconds"], 2),
            "end_seconds": round(active["last_seen_seconds"], 2),
            "peak_confidence": round(active["peak_confidence"], 3),
            "snapshot_frame": active["snapshot_frame"],
            "clean_snapshot_frame": self._clean_snapshot_frame,
        }
        self._clean_snapshot_frame = None
        self._next_id += 1
        return event
