"""
Stage 02 — Segment
==================
Turn the raw Hindi auto-caption (word-timed, with rolling-window repeats)
into clean, sentence-level segments with start/end times, and attach the
parallel English reference text by time overlap.

YouTube json3 structure we rely on:
  events[].tStartMs                 — event start (ms)
  events[].segs[].utf8              — a word/punct chunk
  events[].segs[].tOffsetMs         — word offset within the event (ms)
  => absolute word time = tStartMs + (tOffsetMs or 0)

Output: offline/build/transcript.json
  { "video_id", "segments": [ {id, start, end, hindi, english_ref}, ... ] }

Run:  .venv\\Scripts\\python.exe offline\\02_segment.py
"""

from __future__ import annotations

import json
import re

import config

# Sentence boundary = Hindi danda or ASCII . ? ! (keep delimiter out of text)
_SENT_SPLIT = re.compile(r"(?<=[।.?!])\s+")


def _flatten_words(path):
    """Return [(abs_time_s, word), …] deduped of rolling-window repeats."""
    data = json.load(open(path, encoding="utf-8"))
    words = []
    for e in data.get("events", []):
        segs = e.get("segs")
        if not segs:
            continue
        base = e.get("tStartMs", 0)
        for s in segs:
            txt = s.get("utf8", "")
            if not txt or txt == "\n":
                continue
            t = (base + (s.get("tOffsetMs") or 0)) / 1000.0
            words.append((t, txt))

    # Dedupe: auto-captions re-emit the tail of the previous window. Drop any
    # word whose (rounded time, text) already appeared.
    seen = set()
    out = []
    for t, w in sorted(words, key=lambda x: x[0]):
        key = (round(t, 2), w.strip())
        if key in seen:
            continue
        seen.add(key)
        out.append((t, w))
    return out


def _english_segments(path):
    """Return [(start_s, end_s, text), …] from the English reference track."""
    if not path.exists():
        return []
    data = json.load(open(path, encoding="utf-8"))
    segs = []
    for e in data.get("events", []):
        ss = e.get("segs")
        if not ss:
            continue
        text = "".join(s.get("utf8", "") for s in ss).replace("\n", " ").strip()
        if not text:
            continue
        start = e.get("tStartMs", 0) / 1000.0
        end = start + e.get("dDurationMs", 0) / 1000.0
        segs.append((start, end, text))
    return segs


def _english_for_span(eng_segs, start, end):
    """Concatenate English ref lines that overlap [start, end]."""
    parts = [t for (s, e, t) in eng_segs if e > start and s < end]
    return " ".join(parts).strip()


def segment():
    config.utf8_stdout()

    words = _flatten_words(config.sub_path(config.HINDI_SUB_LANG))
    eng = _english_segments(config.sub_path(config.ENGLISH_REF_LANG))
    if not words:
        raise SystemExit("No Hindi words parsed — run 01_fetch.py first.")

    # Reconstruct the full Hindi string while keeping a char->time index so we
    # can recover each sentence's time span after splitting on punctuation.
    full = ""
    char_time = []  # char_time[i] = abs time of the word that char i belongs to
    for t, w in words:
        chunk = w if w.startswith(" ") or not full else " " + w
        full += chunk
        char_time.extend([t] * len(chunk))
    full = full.strip()

    # Split into sentences and map each back to a (start,end) using char_time.
    segments = []
    cursor = 0
    sid = 0
    for sent in _SENT_SPLIT.split(full):
        sent = sent.strip()
        if not sent:
            continue
        idx = full.find(sent, cursor)
        if idx < 0:
            idx = cursor
        start = char_time[idx] if idx < len(char_time) else (segments[-1]["end"] if segments else 0)
        end_idx = min(idx + len(sent), len(char_time) - 1)
        end = char_time[end_idx]
        cursor = idx + len(sent)
        # Guard against zero/negative durations from caption jitter.
        if end <= start:
            end = start + 1.5
        segments.append({
            "id": sid,
            "start": round(start, 2),
            "end": round(end, 2),
            "hindi": sent,
            "english_ref": _english_for_span(eng, start, end),
        })
        sid += 1

    # Backfill each end to the next segment's start when there's a gap, so the
    # avatar has the full spoken window to sign in (helps slow signing).
    for i in range(len(segments) - 1):
        nxt = segments[i + 1]["start"]
        if nxt > segments[i]["end"]:
            segments[i]["end"] = round(min(nxt, segments[i]["end"] + 4.0), 2)

    out = {"video_id": config.VIDEO_ID, "segment_count": len(segments), "segments": segments}
    config.TRANSCRIPT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✓ {len(segments)} segments → {config.TRANSCRIPT_JSON.relative_to(config.ROOT.parent)}")
    for s in segments[:6]:
        print(f"  [{s['start']:6.2f}–{s['end']:6.2f}] {s['hindi'][:48]}")
        if s["english_ref"]:
            print(f"             EN: {s['english_ref'][:48]}")


if __name__ == "__main__":
    segment()
