"""DoorWatch: delete old recording segments so storage stays bounded."""

import json
import time
from pathlib import Path

RETENTION_DAYS = 14
MAX_TOTAL_GB = 90
DRY_RUN = False


def sweep(data_dir: Path, protected: set[Path] | None = None) -> list[Path]:
    protected = {p.resolve() for p in (protected or set())}
    segments = sorted(
        data_dir.glob("*/segment_*.mp4"),
        key=lambda p: p.stat().st_mtime,
    )
    cutoff = time.time() - RETENTION_DAYS * 24 * 60 * 60
    total = sum(p.stat().st_size for p in segments)
    max_bytes = MAX_TOTAL_GB * 1000**3

    doomed: list[Path] = []
    for path in segments:
        if path.resolve() in protected:
            continue
        too_old = path.stat().st_mtime < cutoff
        over_cap = total > max_bytes
        if too_old or over_cap:
            doomed.append(path)
            total -= path.stat().st_size

    for path in doomed:
        age_days = (time.time() - path.stat().st_mtime) / 86400
        action = "Would delete" if DRY_RUN else "Deleting"
        print(f"[retention] {action} {path} ({age_days:.1f} days old)")
        if not DRY_RUN:
            path.unlink()

    if doomed and not DRY_RUN:
        _remove_orphan_events(data_dir, {p.name for p in doomed})
    return doomed


def _remove_orphan_events(data_dir: Path, deleted_segments: set[str]) -> None:
    for events_file in data_dir.glob("*/events.json"):
        events = json.loads(events_file.read_text())
        kept = []
        for event in events:
            start = (event.get("recording_start") or {}).get("segment")
            if start in deleted_segments:
                for key in ("snapshot", "clean_snapshot"):
                    name = event.get(key)
                    if name:
                        (events_file.parent / name).unlink(missing_ok=True)
                print(f"[retention] Removed event #{event['id']} from {events_file.parent.name}")
            else:
                kept.append(event)
        if len(kept) != len(events):
            events_file.write_text(json.dumps(kept, indent=2))
