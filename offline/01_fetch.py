"""
Stage 01 — Fetch
================
Pull the chosen video's subtitle tracks with yt-dlp (android client) into
offline/data/. We deliberately do NOT need the video file itself: the Chrome
extension overlays the avatar on the real YouTube page, so we only need the
text + timing here to build the animation timeline.

Outputs:
  offline/data/<id>.hi-orig.json3   (Hindi original — source text + timing)
  offline/data/<id>.hi.json3        (English reference translation)

Run:  .venv\\Scripts\\python.exe offline\\01_fetch.py
Idempotent: skips languages already downloaded unless --force.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import config


def fetch(force: bool = False) -> None:
    config.utf8_stdout()

    missing = [l for l in config.SUB_LANGS if force or not config.sub_path(l).exists()]
    if not missing:
        print("✓ All subtitle tracks already present:", config.SUB_LANGS)
        return

    print(f"Fetching subtitle tracks {missing} for {config.VIDEO_ID} …")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-warnings",
        "--extractor-args", config.YTDLP_EXTRACTOR_ARGS,
        "--skip-download",
        "--write-subs", "--write-auto-subs",
        "--sub-langs", ",".join(missing),
        "--sub-format", "json3",
        "-o", str(config.DATA / "%(id)s.%(ext)s"),
        config.VIDEO_URL,
    ]
    # yt-dlp writes files itself; we just surface its log.
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (proc.stdout or "").splitlines():
        if any(k in line.lower() for k in ("writing", "error", "downloading subtitles")):
            print("  " + line)

    # Verify
    have = [l for l in config.SUB_LANGS if config.sub_path(l).exists()]
    miss = [l for l in config.SUB_LANGS if not config.sub_path(l).exists()]
    print(f"\n✓ Have: {have}")
    if miss:
        # The English ref is nice-to-have; only the Hindi track is mandatory.
        level = "WARN" if config.HINDI_SUB_LANG in have else "FATAL"
        print(f"⚠ {level}: missing {miss} (YouTube may have rate-limited; rerun later).")
        if config.HINDI_SUB_LANG not in have:
            sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    fetch(**vars(ap.parse_args()))
