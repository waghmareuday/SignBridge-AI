"""
SignBridge AI — Offline Pipeline Config
=======================================
Shared constants + paths for the curated single-video build pipeline.

The whole offline pipeline turns ONE chosen Hindi video into a perfectly
timed, correct ISL animation timeline that the Chrome extension plays back
in sync with YouTube. Everything here is keyed off VIDEO_ID.

Chosen demo video (decided 2026-06-19):
  GqsaSD_0MKc — "टीवी की सच्चाई" (The Truth About TV), Pun Toon Kids, 4:02.
  A children's moral story: slow, concrete vocabulary, clear narration.
  Has a real human English subtitle track + an auto Hindi caption track,
  giving us bilingual, timestamped ground truth (no ASR guesswork).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Cap native BLAS thread pools BEFORE numpy/torch/mediapipe load — otherwise
# Windows hits "OpenBLAS: Memory allocation failed" when these heavy libs are
# pulled in transitively (e.g. via langchain). Must run at import time.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# ── The video ────────────────────────────────────────────────────────────────
VIDEO_ID  = "GqsaSD_0MKc"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"

# yt-dlp needs the android player client to bypass YouTube's web bot wall on
# this machine/IP; the default web client returns "video not available".
YTDLP_EXTRACTOR_ARGS = "youtube:player_client=android"

# Subtitle languages to pull. hi-orig = auto caption of the ORIGINAL Hindi
# audio (our source text). hi = the manually-authored track which on this
# video is actually English — we keep it as a parallel reference translation.
SUB_LANGS        = ["hi-orig", "hi"]
HINDI_SUB_LANG   = "hi-orig"   # source of truth for spoken Hindi
ENGLISH_REF_LANG = "hi"        # mislabeled-but-real English reference

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent          # offline/
DATA      = ROOT / "data"                             # raw yt-dlp output
BUILD     = ROOT / "build"                            # generated artifacts
DATA.mkdir(exist_ok=True)
BUILD.mkdir(exist_ok=True)

# Raw subtitle files (yt-dlp writes <id>.<lang>.json3)
def sub_path(lang: str) -> Path:
    return DATA / f"{VIDEO_ID}.{lang}.json3"

# Pipeline artifacts (each stage reads the previous one's output)
TRANSCRIPT_JSON = BUILD / "transcript.json"        # 02 — timed Hindi segments
GLOSS_JSON      = BUILD / "gloss_timeline.json"    # 03 — ISL gloss per segment (HAND-EDITABLE)
SIGNBANK_JSON   = BUILD / "signbank.json"          # 04 — gloss -> animation clip
TIMELINE_JSON   = BUILD / "animation_timeline.json"  # 05 — final, fed to extension

# Where the extension loads the finished timeline from.
EXTENSION_TIMELINE = ROOT.parent / "extension" / "timeline.json"


def ffmpeg_exe() -> str:
    """Path to the pip-installed ffmpeg binary (no system install needed)."""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def utf8_stdout() -> None:
    """Force UTF-8 so Devanagari prints don't crash on Windows cp1252."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
