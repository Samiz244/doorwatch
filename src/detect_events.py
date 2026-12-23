"""DoorWatch: turn per-frame detections in a video into timestamped events."""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect_video import CONFIDENCE, MODEL_NAME, TARGET_CLASSES
from event_tracker import EventTracker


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

    tracker = EventTracker()
    events: list[dict] = []

    def save_event(event: dict | None) -> None:
        if event is None:
            return
        snapshot_name = f"event_{event['id']:03d}.jpg"
        cv2.imwrite(str(output_dir / snapshot_name), event.pop("snapshot_frame"))
        clean_frame = event.pop("clean_snapshot_frame", None)
        if clean_frame is not None:
            clean_name = f"event_{event['id']:03d}_clean.jpg"
            cv2.imwrite(str(output_dir / clean_name), clean_frame)
            event["clean_snapshot"] = clean_name
        event["snapshot"] = snapshot_name
        event["video"] = str(input_path)
        events.append(event)

    results = model.predict(
        source=str(input_path),
        classes=TARGET_CLASSES,
        conf=CONFIDENCE,
        stream=True,
        verbose=False,
    )

    for frame_number, result in enumerate(results):
        detections = [
            (result.names[int(class_id)], float(confidence))
            for class_id, confidence in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist()
            )
        ]
        annotated = result.plot() if detections else None
        save_event(tracker.update(frame_number / fps, detections, annotated, result.orig_img))

    save_event(tracker.close())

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
