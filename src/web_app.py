"""DoorWatch: iPhone-friendly live view, event list, and playback.

Run on the camera computer, open http://<computer-ip>:5050 on a phone
connected to the same Wi-Fi. Home network only - do not expose this
server to the public internet; it has no login yet.
"""

import json
import signal
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, send_from_directory
from ultralytics import YOLO
from werkzeug.serving import make_server

from detect_video import CAMERA_INDEX, CONFIDENCE, MODEL_NAME, TARGET_CLASSES
from event_tracker import EventTracker
from recorder import SegmentRecorder
from retention import sweep

app = Flask(__name__)

SESSION_START_WALL = datetime.now()
SESSION_START_MONO = time.monotonic()
SESSION_DIR = Path("data/live") / SESSION_START_WALL.strftime("%Y%m%d-%H%M%S")
SESSION_DIR.mkdir(parents=True, exist_ok=True)

recorder = SegmentRecorder(SESSION_DIR, SESSION_START_WALL)

state_lock = threading.Lock()
stop_event = threading.Event()
latest_jpeg: bytes | None = None
events: list[dict] = []
event_active = False


def save_event(event: dict | None) -> None:
    if event is None:
        return
    snapshot_name = f"event_{event['id']:03d}.jpg"
    cv2.imwrite(str(SESSION_DIR / snapshot_name), event.pop("snapshot_frame"))
    clean_frame = event.pop("clean_snapshot_frame", None)
    if clean_frame is not None:
        clean_name = f"event_{event['id']:03d}_clean.jpg"
        cv2.imwrite(str(SESSION_DIR / clean_name), clean_frame)
        event["clean_snapshot"] = clean_name
    start_seconds = event.pop("start_seconds")
    end_seconds = event.pop("end_seconds")
    start_wall = SESSION_START_WALL + timedelta(seconds=start_seconds)
    end_wall = SESSION_START_WALL + timedelta(seconds=end_seconds)
    event["start_time"] = start_wall.isoformat(timespec="seconds")
    event["end_time"] = end_wall.isoformat(timespec="seconds")
    event["recording_start"] = recorder.locate(start_seconds)
    event["recording_end"] = recorder.locate(end_seconds)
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
    capture = cv2.VideoCapture(CAMERA_INDEX)
    if not capture.isOpened():
        raise RuntimeError("Could not open camera. Check macOS camera permission.")

    tracker = EventTracker()
    print(f"Camera running. Events save to {SESSION_DIR}.")
    last_sweep = time.monotonic()
    try:
        while not stop_event.is_set():
            if time.monotonic() - last_sweep > 3600:
                current = recorder.segments[-1]["filename"] if recorder.segments else None
                protected = {SESSION_DIR / current} if current else set()
                sweep(Path("data/live"), protected=protected)
                last_sweep = time.monotonic()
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
            recorder.write(frame, elapsed)
            closed_event = tracker.update(elapsed, detections, annotated, frame)
            save_event(closed_event)
            if closed_event is not None:
                recorder.close()  # finalize segment so the event can play now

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
        recorder.close()
        capture.release()


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DoorWatch</title>
<style>
  body { font-family: -apple-system, sans-serif; margin: 0; background: #111; color: #eee; }
  header { padding: 14px 16px 6px; font-size: 22px; font-weight: 700; }
  nav { padding: 0 16px 12px; display: flex; gap: 10px; }
  nav a { color: #eee; background: #1f2937; padding: 10px 18px;
          border-radius: 999px; text-decoration: none; font-weight: 700; }
  #status { margin: 0 16px 12px; padding: 12px; border-radius: 12px;
            text-align: center; font-size: 20px; font-weight: 700; background: #14532d; }
  #status.active { background: #7f1d1d; }
  #live { width: 100%; display: block; }
  h2 { margin: 18px 16px 8px; font-size: 18px; }
  #player-section { margin: 0 16px; }
  #player { width: 100%; border-radius: 12px; background: #000; }
  #player-note { color: #f7c948; min-height: 20px; }
  #timeline { position: relative; height: 18px; background: #333;
              border-radius: 9px; margin-top: 8px; }
  #event-segment { position: absolute; top: 0; height: 100%;
                   background: #f7c948; border-radius: 9px; }
  #playhead { position: absolute; top: -2px; width: 3px; height: 22px; background: #fff; }
  .close-btn { display: inline-block; margin: 14px 0; color: #111; background: #f7c948;
               padding: 12px 22px; border-radius: 999px; text-decoration: none;
               font-weight: 700; font-size: 17px; }
  .event { display: flex; gap: 12px; margin: 10px 16px; padding: 10px;
           background: #1f2937; border-radius: 12px; align-items: center; cursor: pointer; }
  .event img { width: 96px; border-radius: 8px; }
  .types { font-size: 18px; font-weight: 700; text-transform: capitalize; }
  .times { color: #cbd5e1; margin-top: 4px; }
  .empty { margin: 10px 16px; color: #94a3b8; }
</style>
</head>
<body>
<header>DoorWatch</header>
<nav>
  <a href="/">Live</a>
  <a href="/events">Events</a>
</nav>

<section id="live-section">
  <div id="status">Connecting...</div>
  <img id="live" src="/video_feed" alt="Live camera view">
</section>

<section id="player-section" hidden>
  <h2 id="player-title">Event playback</h2>
  <video id="player" controls playsinline></video>
  <div id="timeline">
    <div id="event-segment"></div>
    <div id="playhead"></div>
  </div>
  <p id="player-note"></p>
  <p><a id="clean-link" href="#" target="_blank" hidden>View clean snapshot</a></p>
  <a class="close-btn" href="/events">Close event</a>
</section>

<section id="events-section" hidden>
  <h2>Events</h2>
  <div id="events"><p class="empty">No events yet.</p></div>
</section>

<script>
const player = document.getElementById('player');
const segmentBar = document.getElementById('event-segment');
const playhead = document.getElementById('playhead');
const timeline = document.getElementById('timeline');
const note = document.getElementById('player-note');
const path = window.location.pathname;

let segmentList = [];
let currentEvent = null;
let currentSegment = null;
async function openEvent(event) {
  document.getElementById('player-title').textContent =
    'Event #' + event.id + ' - ' + event.types.join(', ');
  const cleanLink = document.getElementById('clean-link');
  if (event.clean_snapshot) {
    cleanLink.href = '/snapshots/' + event.clean_snapshot;
    cleanLink.hidden = false;
  } else {
    cleanLink.hidden = true;
  }
  if (!event.recording_start) {
    note.textContent = 'This event has no recording. Pick a newer event.';
    return;
  }
  if (!event.recording_ready) {
    note.textContent = 'Recording segment is still finishing. Retrying...';
    setTimeout(async () => {
      const data = await (await fetch('/api/events')).json();
      const fresh = data.events.find(e => e.id === event.id);
      if (fresh) openEvent(fresh);
    }, 3000);
    return;
  }
  note.textContent = '';
  currentEvent = event;
  currentSegment = event.recording_start.segment;
  player.src = '/recordings/' + event.recording_start.segment;
  player.onloadedmetadata = () => {
    const duration = player.duration;
    const start = event.recording_start.offset_seconds;
    const end = (event.recording_end &&
      event.recording_end.segment === event.recording_start.segment)
      ? event.recording_end.offset_seconds : duration;
    segmentBar.style.left = (start / duration * 100) + '%';
    segmentBar.style.width = ((end - start) / duration * 100) + '%';
    player.currentTime = start;
    player.play();
  };
  player.onerror = () => {
    note.textContent = 'Video failed to load. Check the server terminal.';
  };
}

player.ontimeupdate = () => {
  if (player.duration) {
    playhead.style.left = (player.currentTime / player.duration * 100) + '%';
  }
};

player.onended = () => {
  const index = segmentList.indexOf(currentSegment);
  const next = segmentList[index + 1];
  if (!next) return;
  currentSegment = next;
  player.src = '/recordings/' + next;
  player.onloadedmetadata = () => {
    const duration = player.duration;
    const end = (currentEvent.recording_end &&
      currentEvent.recording_end.segment === next)
      ? currentEvent.recording_end.offset_seconds : duration;
    const start = (currentEvent.recording_start.segment === next)
      ? currentEvent.recording_start.offset_seconds : 0;
    segmentBar.style.left = (start / duration * 100) + '%';
    segmentBar.style.width = ((end - start) / duration * 100) + '%';
    player.currentTime = 0;
    player.play();
  };
};
timeline.onclick = (e) => {
  if (!player.duration) return;
  const rect = timeline.getBoundingClientRect();
  player.currentTime = (e.clientX - rect.left) / rect.width * player.duration;
};

async function refresh() {
  try {
    const data = await (await fetch('/api/events')).json();
    const status = document.getElementById('status');
    status.textContent = data.event_active ? 'EVENT ACTIVE' : 'No event';
    status.className = data.event_active ? 'active' : '';
    const list = data.events.slice().reverse();
    const box = document.getElementById('events');
    if (!list.length) {
      box.innerHTML = '<p class="empty">No events yet.</p>';
      return;
    }
    box.innerHTML = list.map(e => `
      <div class="event" onclick="window.location.href='/event/${e.id}'">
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

if (path === '/events') {
  document.getElementById('live-section').hidden = true;
  document.getElementById('events-section').hidden = false;
  refresh();
  setInterval(refresh, 2000);
} else if (path.startsWith('/event/')) {
  document.getElementById('live-section').hidden = true;
  document.getElementById('player-section').hidden = false;
  const eventId = Number(path.split('/')[2]);
  fetch('/api/events').then(r => r.json()).then(data => {
    segmentList = data.segments|| [];
    const event = data.events.find(e => e.id === eventId);
    if (event) openEvent(event);
    else note.textContent = 'Event not found. It may be from an older session.';
  });
} else {
  refresh();
  setInterval(refresh, 2000);
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    response = Response(PAGE, mimetype="text/html")
    response.headers["Cache-Control"] = "no-store"
    return response

@app.route("/events")
@app.route("/event/<int:event_id>")
def pages(event_id=None):
    return index()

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
    current_segment = recorder.segments[-1]["filename"] if recorder.segments else None
    with state_lock:
        result = []
        for event in events:
            item = dict(event)
            start = item.get("recording_start")
            item["recording_ready"] = bool(
                start and start["segment"] != current_segment
            )
            result.append(item)
        return jsonify({
    "event_active": event_active,
    "events": result,
    "segments": [s["filename"] for s in recorder.segments],
})


@app.route("/snapshots/<path:filename>")
def snapshots(filename):
    return send_from_directory(SESSION_DIR.resolve(), filename)


@app.route("/recordings/<path:filename>")
def recordings(filename):
    return send_from_directory(
        SESSION_DIR.resolve(), filename, conditional=True
    )


if __name__ == "__main__":
    sweep(Path("data/live"))
    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    camera_thread.start()
    server = make_server("0.0.0.0", 5050, app, threaded=True)

    def handle_stop(signum, frame):
        print("Stopping: closing event and finalizing recording...")
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_stop)
    print("DoorWatch live view: http://<this-computer-address>:5050")
    print(f"Session data: {SESSION_DIR}")
    server.serve_forever()
    camera_thread.join(timeout=5)
    print("Stopped cleanly.")
