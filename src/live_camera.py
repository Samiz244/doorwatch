"""DoorWatch: live camera detection with timestamped events."""

import json
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from detect_events import GAP_SECONDS, MIN_TYPE_FRAMES, MIN_TYPE_SHARE, TYPE_ORDER
from detect_video import CONFIDENCE, MODEL_NAME, TARGET_CLASSES


def main() -> None:
    model = YOLO(MODEL_NAME)
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError(
            "Could not open camera. Check macOS camera permission "
            "for VS Code or Terminal in System Settings > Privacy & Security > Camera."
        )

    session_dir = Path("data/live") / datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    events: list[dict] = []
    active: dict | None = None

    def close_event() -> None:
        nonlocal active
        if active is None:
            return
        event_id = len(events) + 1
        snapshot_name = f"event_{event_id:03d}.jpg"
        cv2.imwrite(str(session_dir / snapshot_name), active["snapshot"])
        dominant = max(active["type_frames"].values(), default=0)
        min_frames = max(MIN_TYPE_FRAMES, MIN_TYPE_SHARE * dominant)
        types = [
            t for t in TYPE_ORDER if active["type_frames"].get(t, 0) >= min_frames
        ] or [t for t in TYPE_ORDER if t in active["type_frames"]]
        event = {
            "id": event_id,
            "types": types,
            "type_frames": active["type_frames"],
            "start_time": active["start_time"].isoformat(timespec="seconds"),
            "end_time": active["last_seen_time"].isoformat(timespec="seconds"),
            "peak_confidence": round(active["peak_confidence"], 3),
            "snapshot": snapshot_name,
        }
        events.append(event)
        (session_dir / "events.json").write_text(
            json.dumps(events, indent=2), encoding="utf-8"
        )
        print(f"Event #{event_id} ended: {types} {event['start_time']} to {event['end_time']}")
        active = None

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
            now_wall = datetime.now()

            if detections:
                if active is None:
                    active = {
                        "start_time": now_wall,
                        "last_seen_time": now_wall,
                        "last_seen_mono": now_mono,
                        "type_frames": {},
                        "peak_confidence": 0.0,
                        "snapshot": None,
                    }
                    print(f"Event started at {now_wall:%H:%M:%S}")
                active["last_seen_time"] = now_wall
                active["last_seen_mono"] = now_mono
                for name in {name for name, _ in detections}:
                    active["type_frames"][name] = active["type_frames"].get(name, 0) + 1
                best = max(confidence for _, confidence in detections)
                if best > active["peak_confidence"]:
                    active["peak_confidence"] = best
                    active["snapshot"] = annotated.copy()
            elif active is not None and now_mono - active["last_seen_mono"] > GAP_SECONDS:
                close_event()

            instant_fps = 1.0 / max(now_mono - previous_time, 1e-6)
            fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps
            previous_time = now_mono

            status = "EVENT ACTIVE" if active is not None else "No event"
            color = (0, 0, 255) if active is not None else (0, 255, 0)
            cv2.putText(
                annotated, f"{status}  FPS: {fps:.1f}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
            )
            cv2.imshow("DoorWatch Live Camera", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        close_event()
        capture.release()
        cv2.destroyAllWindows()
        print(f"Session saved to {session_dir} with {len(events)} event(s).")


if __name__ == "__main__":
    main()