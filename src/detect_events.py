"""DoorWatch: turn per-frame detections into timestamped events."""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect_video import CONFIDENCE, MODEL_NAME, TARGET_CLASSES

GAP_SECONDS = 5.0  # gone longer than this = event over
MIN_TYPE_FRAMES = 15  # a type must appear this many frames to label the event
MIN_TYPE_SHARE = 0.20  # type must reach 20% of the dominant type's frames
TYPE_ORDER = ["person", "car", "cat", "dog"]


def detect_events(input_path: Path, output_dir: Path) -> list[dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL_NAME)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    capture.release()

    events: list[dict] = []
    active: dict | None = None

    def close_event() -> None:
        nonlocal active
        if active is None:
            return
        event_id = len(events) + 1
        snapshot_name = f"event_{event_id:03d}.jpg"
        cv2.imwrite(str(output_dir / snapshot_name), active["snapshot"])
        dominant_frames = max(active["type_frames"].values(), default=0)
        min_frames = max(MIN_TYPE_FRAMES, MIN_TYPE_SHARE * dominant_frames)
        events.append(
            {
                "id": event_id,
                "types": [
                    t
                    for t in TYPE_ORDER
                    if active["type_frames"].get(t, 0) >= min_frames
                ]
                or [t for t in TYPE_ORDER if t in active["type_frames"]],
                "type_frames": active["type_frames"],
                "start_seconds": round(active["start"], 2),
                "end_seconds": round(active["last_seen"], 2),
                "peak_confidence": round(active["peak_confidence"], 3),
                "snapshot": snapshot_name,
                "video": str(input_path),
            }
        )
        active = None

    results = model.predict(
        source=str(input_path),
        classes=TARGET_CLASSES,
        conf=CONFIDENCE,
        stream=True,
        verbose=False,
    )

    for frame_number, result in enumerate(results):
        now = frame_number / fps
        detections = [
            (result.names[int(class_id)], float(confidence))
            for class_id, confidence in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist()
            )
        ]

        if detections:
            if active is None:
                active = {
                    "start": now,
                    "last_seen": now,
                    "type_frames": {},
                    "peak_confidence": 0.0,
                    "snapshot": None,
                }
            active["last_seen"] = now
            for name in {name for name, _ in detections}:
                active["type_frames"][name] = active["type_frames"].get(name, 0) + 1
            best_confidence = max(confidence for _, confidence in detections)
            if best_confidence > active["peak_confidence"]:
                active["peak_confidence"] = best_confidence
                active["snapshot"] = result.plot()
        elif active is not None and now - active["last_seen"] > GAP_SECONDS:
            close_event()

    close_event()

    events_path = output_dir / "events.json"
    events_path.write_text(json.dumps(events, indent=2), encoding="utf-8")

    print(f"Events found: {len(events)}")
    for event in events:
        print(
            f"  #{event['id']} {event['types']} "
            f"{event['start_seconds']}s to {event['end_seconds']}s"
        )
    print(f"Event list saved to: {events_path}")
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect DoorWatch events in a video.")
    parser.add_argument("input", type=Path, help="Input video path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to save events.json and snapshots",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or Path("data/events") / args.input.stem
    detect_events(args.input, output_dir)


if __name__ == "__main__":
    main()