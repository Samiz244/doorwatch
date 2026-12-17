"""DoorWatch: iPhone-friendly live view and event list on home Wi-Fi.

Run on the camera computer, open http://<computer-ip>:5000 on a phone
connected to the same Wi-Fi. Home network only - do not expose this
server to the public internet; it has no login yet.
"""

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, send_from_directory
from ultralytics import YOLO

from detect_video import CONFIDENCE, MODEL_NAME, TARGET_CLASSES
from event_tracker import EventTracker

app = Flask(__name__)

SESSION_START_WALL = datetime.now()
SESSION_START_MONO = time.monotonic()
SESSION_DIR = Path("data/live") / SESSION_START_WALL.strftime("%Y%m%d-%H%M%S")
SESSION_DIR.mkdir(parents=True, exist_ok=True)

state_lock = threading.Lock()
latest_jpeg: bytes | None = None
events: list[dict] = []
event_active = False


def save_event(event: dict | None) -> None:
    if event is None:
        return
    snapshot_name = f"event_{event['id']:03d}.jpg"
    cv2.imwrite(str(SESSION_DIR / snapshot_name), event.pop("snapshot_frame"))
    start_wall = SESSION_START_WALL + timedelta(seconds=event.pop("start_seconds"))
    end_wall = SESSION_START_WALL + timedelta(seconds=event.pop("end_seconds"))
    event["start_time"] = start_wall.isoformat(timespec="seconds")
    event["end_time"] = end_wall.isoformat(timespec="seconds")
    event["snapshot"] = snapshot_name
    with state_lock:
        events.append(event)
        snapshot_events = list(events)
    (SESSION_DIR / "events.json").write_text(
        json.dumps(snapshot_events, indent=2), encoding="utf-8"
    )
    print(f"Event #{event['id']} ended: {event['types']} {event['start_time']}")


def camera_loop() -> None:
    global latest_jpeg, event_active
    model = YOLO(MODEL_NAME)
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open camera. Check macOS camera permission.")

    tracker = EventTracker()
    print(f"Camera running. Events save to {SESSION_DIR}.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                time.sleep(0.1)
                continue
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
            elapsed = time.monotonic() - SESSION_START_MONO
            save_event(tracker.update(elapsed, detections, annotated))

            status = "EVENT ACTIVE" if tracker.is_active else "No event"
            color = (0, 0, 255) if tracker.is_active else (0, 255, 0)
            cv2.putText(
                annotated, status, (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
            )
            ok, jpeg = cv2.imencode(".jpg", annotated)
            if ok:
                with state_lock:
                    latest_jpeg = jpeg.tobytes()
                    event_active = tracker.is_active
    finally:
        save_event(tracker.close())
        capture.release()


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DoorWatch</title>
<style>
  body { font-family: -apple-system, sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 14px 16px; font-size: 22px; font-weight: 700; }
  #status { margin: 0 16px 12px; padding: 12px; border-radius: 12px;
            text-align: center; font-size: 20px; font-weight: 700; background: #14532d; }
  #status.active { background: #7f1d1d; }
  #live { width: 100%; display: block; }
  h2 { margin: 18px 16px 8px; font-size: 18px; }
  .event { display: flex; gap: 12px; margin: 10px 16px; padding: 10px;
           background: #1f2937; border-radius: 12px; align-items: center; }
  .event img { width: 96px; border-radius: 8px; }
  .types { font-size: 18px; font-weight: 700; text-transform: capitalize; }
  .times { color: #cbd5e1; margin-top: 4px; }
  .empty { margin: 10px 16px; color: #94a3b8; }
</style>
</head>
<body>
<header>DoorWatch</header>
<div id="status">Connecting...</div>
<img id="live" src="/video_feed" alt="Live camera view">
<h2>Events</h2>
<div id="events"><p class="empty">No events yet.</p></div>
<script>
async function refresh() {
  try {
    const data = await (await fetch('/api/events')).json();
    const status = document.getElementById('status');
    status.textContent = data.event_active ? 'EVENT ACTIVE' : 'No event';
    status.className = data.event_active ? 'active' : '';
    const box = document.getElementById('events');
    if (!data.events.length) {
      box.innerHTML = '<p class="empty">No events yet.</p>';
      return;
    }
    box.innerHTML = data.events.slice().reverse().map(e => `
      <div class="event">
        <img src="/snapshots/${e.snapshot}" alt="Event snapshot">
        <div>
          <div class="types">${e.types.join(', ')}</div>
          <div class="times">${e.start_time.replace('T', ' ')}<br>to ${e.end_time.replace('T', ' ')}</div>
        </div>
      </div>`).join('');
  } catch (err) {
    document.getElementById('status').textContent = 'Connection lost';
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return PAGE


@app.route("/video_feed")
def video_feed():
    def frames():
        while True:
            with state_lock:
                jpeg = latest_jpeg
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            time.sleep(0.05)

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/events")
def api_events():
    with state_lock:
        return jsonify({"event_active": event_active, "events": list(events)})


@app.route("/snapshots/<path:filename>")
def snapshots(filename):
    return send_from_directory(SESSION_DIR.resolve(), filename)


if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    app.run(host="0.0.0.0", port=5050, threaded=True)