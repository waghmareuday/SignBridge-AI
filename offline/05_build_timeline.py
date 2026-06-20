"""
Stage 05 — Build Timeline
========================
Merge the glossed segments with the signbank into the final artifact the Chrome
extension plays back, with absolute video timestamps.

For each segment we spread its glosses across the spoken window [start, end],
weighted by each sign's natural duration, so signing is continuous and stays in
sync with the narration. The renderer samples each clip's frames by progress, so
clips are automatically time-stretched to their allotted slot.

Output (written to BOTH places):
  offline/build/animation_timeline.json
  extension/timeline.json            <- loaded by the overlay at runtime

Shape:
  {
    "video_id", "fps",
    "signbank": { "GLOSS": {frames, duration_ms, fps, mouthing, source}, ... },
    "events":   [ {start, end, gloss, emotion, seg_id}, ... ],   # absolute secs
    "segments": [ {id, start, end, hindi, emotion, gloss:[...]}, ... ]
  }

Run:  .venv\\Scripts\\python.exe offline\\05_build_timeline.py
"""

from __future__ import annotations

import json
from collections import Counter

import config

MIN_SIGN_S = 0.55     # never flash a sign shorter than this
MAX_SIGN_S = 2.40     # don't dwell too long on one sign; leftover window = idle


def build():
    config.utf8_stdout()

    gl = json.loads(config.GLOSS_JSON.read_text(encoding="utf-8"))
    signbank = json.loads(config.SIGNBANK_JSON.read_text(encoding="utf-8"))

    events = []
    for seg in gl["timeline"]:
        glosses = [g for g in seg["gloss"] if g in signbank]
        if not glosses:
            continue
        start, end = seg["start"], seg["end"]
        window = max(MIN_SIGN_S, end - start)
        emotion = seg.get("emotion", "neutral")

        # Duration-weighted split of the window across this segment's glosses.
        weights = [max(MIN_SIGN_S, signbank[g]["duration_ms"] / 1000.0) for g in glosses]
        total_w = sum(weights)
        # Cap total so a long segment with few signs doesn't over-stretch them.
        budget = min(window, sum(min(MAX_SIGN_S, w) for w in weights) * 1.15) if window > 0 else window
        budget = window  # fill the spoken window fully (continuous signing)

        t = start
        for g, w in zip(glosses, weights):
            slot = budget * (w / total_w)
            slot = max(MIN_SIGN_S, slot)
            e_start = round(t, 3)
            e_end = round(min(end, t + slot), 3)
            if e_end <= e_start:
                e_end = round(e_start + MIN_SIGN_S, 3)
            events.append({
                "start": e_start,
                "end": e_end,
                "gloss": g,
                "emotion": emotion,
                "seg_id": seg["id"],
            })
            t = e_end

    events.sort(key=lambda e: e["start"])

    out = {
        "video_id": config.VIDEO_ID,
        "fps": 12,
        "event_count": len(events),
        "signbank": signbank,
        "events": events,
        "segments": [
            {"id": s["id"], "start": s["start"], "end": s["end"],
             "hindi": s["hindi"], "emotion": s.get("emotion", "neutral"),
             "gloss": s["gloss"]}
            for s in gl["timeline"]
        ],
    }

    blob = json.dumps(out, ensure_ascii=False)
    config.TIMELINE_JSON.write_text(blob, encoding="utf-8")
    config.EXTENSION_TIMELINE.write_text(blob, encoding="utf-8")

    src = Counter(signbank[e["gloss"]]["source"] for e in events)
    dur = events[-1]["end"] if events else 0
    print(f"✓ {len(events)} sign events over {dur:.1f}s of video")
    print(f"  → {config.TIMELINE_JSON.relative_to(config.ROOT.parent)}")
    print(f"  → {config.EXTENSION_TIMELINE.relative_to(config.ROOT.parent)}  (overlay loads this)")
    print(f"  file size: {len(blob)/1024:.0f} KB")
    print("  events by sign source:", dict(src))
    print("\n  first events:")
    for e in events[:8]:
        m = signbank[e["gloss"]].get("mouthing", "")
        print(f"   [{e['start']:6.2f}–{e['end']:6.2f}] {e['gloss']:16} "
              f"({e['emotion']:10}) mouth='{m}'")


if __name__ == "__main__":
    build()
