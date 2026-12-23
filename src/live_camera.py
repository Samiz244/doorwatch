"""DoorWatch: live camera detection with timestamped events."""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect_video import CONFIDENCE, MODEL_NAME, TARGET_CLASSES, CAMERA_INDEX
from event_tracker import EventTracker


def main() -> None:
    model = YOLO(MODEL_NAME)
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError(
            "Could not open camera. Check macOS camera permission "
            "for VS Code or Terminal in System Settings > Privacy & Security > Camera."
        )

    session_start_wall = datetime.now()
    session_start_mono = time.monotonic()
    session_dir = Path("data/live") / session_start_wall.strftime("%Y%m%d-%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)

    tracker = EventTracker()
    events: list[dict] = []

    def save_event(event: dict | None) -> None:
        if event is None:
            return
        snapshot_name = f"event_{event['id']:03d}.jpg"
        cv2.imwrite(str(session_dir / snapshot_name), event.pop("snapshot_frame"))
        clean_frame = event.pop("clean_snapshot_frame", None)
        if clean_frame is not None:
            clean_name = f"event_{event['id']:03d}_clean.jpg"
            cv2.imwrite(str(session_dir / clean_name), clean_frame)
            event["clean_snapshot"] = clean_name
        start_wall = session_start_wall + timedelta(seconds=event.pop("start_seconds"))
        end_wall = session_start_wall + timedelta(seconds=event.pop("end_seconds"))
        event["start_time"] = start_wall.isoformat(timespec="seconds")
        event["end_time"] = end_wall.isoformat(timespec="seconds")
        event["snapshot"] = snapshot_name
        events.append(event)
        (session_dir / "events.json").write_text(
            json.dumps(events, indent=2), encoding="utf-8"
        )
        print(
            f"Event #{event['id']} ended: {event['types']} "
            f"{event['start_time']} to {event['end_time']}"
        )

    print(f"Live camera running. Events save to {session_dir}. Press q to quit.")
    previous_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame could not be read. Stopping.")
                break

            result = model.predict(
                frame, classes=TARGET_CLASSES, conf=CONFIDENCE, verbose=False
            )[0]
            annotated = result.plot()
            detections = [
                (result.names[int(class_id)], float(confidence))
                for class_id, confidence in zip(
                    result.boxes.cls.tolist(), result.boxes.conf.tolist()
                )
            ]
            now_mono = time.monotonic()
            elapsed = now_mono - session_start_mono

            was_active = tracker.is_active
            save_event(tracker.update(elapsed, detections, annotated, frame))
            if tracker.is_active and not was_active:
                print(f"Event started at {datetime.now():%H:%M:%S}")

            instant_fps = 1.0 / max(now_mono - previous_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            previous_time = now_mono

            status = "EVENT ACTIVE" if tracker.is_active else "No event"
            color = (0, 0, 255) if tracker.is_active else (0, 255, 0)
            cv2.putText(
                annotated, f"{status}  FPS: {fps:.1f}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
            )
            cv2.imshow("DoorWatch Live Camera", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        save_event(tracker.close())
        capture.release()
        cv2.destroyAllWindows()
        print(f"Session saved to {session_dir} with {len(events)} event(s).")


if __name__ == "__main__":
    main()
