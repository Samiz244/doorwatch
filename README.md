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
- Each event is saved with a timestamp, snapshot, and short clip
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

## Roadmap

- [x] Detect activity in a test video
- [ ] Save timestamped events with snapshots and clips
- [ ] Live camera view
- [ ] Secure live view and notifications for the homeowner
- [ ] Raspberry Pi version