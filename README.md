# DoorWatch

A person detector and environment monitoring system for home safety.

DoorWatch watches the outside of a home and records only activity
that matters: a person approaching, a car in the driveway, or an
animal passing through. It ignores tree shadows, rain, and
headlights.

## How it works

- Smart activity detection, not face recognition
- The system notices activity and records it
- The homeowner decides who someone is and what they did
- Each event is a bookmark on one continuous saved-video timeline,
  saved with a timestamp and snapshot
- On the player, an event shows as a yellow highlighted segment;
  tapping it jumps to that moment, and playback continues past the
  event end unless paused
- Events are kept for two weeks, oldest deleted first
- Person and car events send an immediate notification
- Animal events are added to the activity list

## Privacy

- Detection runs locally, no cloud AI API
- Footage and event data stay private and are never committed
- This public repo contains code only

## Run detection on a video

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/detect_video.py data/test_videos/person_delivery.mp4 data/output/person_delivery_annotated.mp4
```

## Live view on your phone

Run the local web server on the camera computer, then open
`http://<computer-ip>:5050` on a phone on the same Wi-Fi.
The page shows the live annotated view. The Events page lists
timestamped events with snapshots; tapping one opens the recorded
video at that moment, with the event shown as a yellow segment on
the timeline. Playback continues past the event end unless paused.
Recording is clean video at 640x360, 5 fps, in rotating segments,
about 6 GB per day. Home network only: this server has no login
yet and must not be exposed to the public internet.

    python src/web_app.py

Each event also saves a clean full-resolution snapshot with no
detection boxes, linked from the player page as evidence.

Footage is kept for 14 days, oldest deleted first, with a 90 GB
size cap as a safety net. Deletion runs at startup and hourly,
and events whose video is deleted are removed from the list.


## Detect events in a video

Group detections into timestamped events with a snapshot per event.
An event ends after the subject has been gone for more than 5 seconds.

    python src/detect_events.py data/test_videos/person_delivery.mp4

Events are saved to `data/events/<video-name>/events.json` with
snapshots. Event data stays local and is never committed.

## Roadmap

- [x] Detect activity in a test video
- [x] Save timestamped events with snapshots and timeline bookmarks
- [x] Live camera view
- [x] Secure live view and notifications for the homeowner
- [ ] Raspberry Pi version