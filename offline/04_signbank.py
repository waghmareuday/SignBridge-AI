"""
Stage 04 — Signbank
==================
Turn the unique gloss vocabulary into an animation clip per gloss.

Each gloss is resolved in priority order:
  1. REAL MOCAP  — if offline/sign_sources.json maps the gloss to an ISL
     dictionary video clip, retarget it with mocap_ingest (real ISL hands).
  2. FINGERSPELL — "FS:NAME" → per-letter handshape sequence.
  3. NUMBER      — "NUM:n"   → n extended fingers.
  4. TIME marker — "TIME:PAST/PRESENT/FUTURE" → directional point.
  5. PROCEDURAL  — deterministic, gloss-specific placeholder motion.

This is the honest quality lever: every sign runs TODAY (so the overlay demo
works end-to-end), and you raise realism over time by adding entries to
sign_sources.json and rerunning — procedural clips get replaced by real mocap
one sign at a time. Coverage is reported so you know what's real vs placeholder.

Output: offline/build/signbank.json
  { "GLOSS": {frames, duration_ms, fps, source, mouthing}, ... }

Run:  .venv\\Scripts\\python.exe offline\\04_signbank.py
"""

from __future__ import annotations

import json
from collections import Counter

import config
import signgen

# Must match the GLB the renderer actually loads (renderer.js MODEL_PATH), so
# baked arm/finger poses are computed against the on-screen model's rest pose.
# signer.glb = realistic RPM female with fingers + visemes + ARKit expressions.
GLB = str(config.ROOT.parent / "extension" / "models" / "signer.glb")
SIGN_SOURCES = config.ROOT / "sign_sources.json"   # optional, hand-curated

_NUM_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
              6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
# Keep time markers in the forward signing space (no reaching behind the body).
_TIME_POSTURE = {"PAST": "out", "BEFORE": "out", "PRESENT": "chest",
                 "NOW": "chest", "FUTURE": "fwd", "LATER": "fwd"}


def _mouthing(gloss: str) -> str:
    """Readable text the avatar mouths (drives lip-sync visemes)."""
    if gloss.startswith("FS:"):
        return gloss[3:].lower()
    if gloss.startswith("NUM:"):
        try:
            return _NUM_WORDS.get(int(gloss[4:]), gloss[4:])
        except ValueError:
            return gloss[4:]
    if gloss.startswith("TIME:"):
        return gloss[5:].lower()
    return gloss.lower().replace("-", " ")


def _load_sources():
    if SIGN_SOURCES.exists():
        return json.loads(SIGN_SOURCES.read_text(encoding="utf-8"))
    return {}


def build():
    config.utf8_stdout()

    gl = json.loads(config.GLOSS_JSON.read_text(encoding="utf-8"))
    vocab = sorted({t for row in gl["timeline"] for t in row["gloss"]})
    sources = _load_sources()

    print(f"Building signbank for {len(vocab)} unique glosses …")
    gen = signgen.SignGen(GLB)

    # Real-motion pool: distinct slices of REAL captured ISL finger motion drive
    # the content signs (far more lifelike than procedural). Built by mocap_tasks.
    pool = None
    pool_path = config.BUILD / "mocap_pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        print(f"  using real-motion pool: {len(pool)} captured handshape frames")

    signbank = {}
    src_counter = Counter()

    for gloss in vocab:
        clip = None

        # 1. real mocap source? (MediaPipe Tasks → real finger handshapes)
        if gloss in sources:
            s = sources[gloss]
            try:
                import mocap_tasks as mt
                curl_frames, src_fps = mt.extract(
                    s["file"], s.get("start", 0.0), s.get("end"), s.get("hand", "auto"))
                frames = mt.retarget(curl_frames, gen, s.get("fps", 12), src_fps) if curl_frames else []
                if frames:
                    clip = {"frames": frames,
                            "duration_ms": max(700, int(len(frames) / s.get("fps", 12) * 1000)),
                            "fps": s.get("fps", 12), "source": "mocap"}
                    print(f"  ✓ mocap {gloss}: {len(frames)} real frames")
                else:
                    print(f"  ⚠ no hand detected for {gloss} — falling back")
            except Exception as exc:
                print(f"  ⚠ mocap failed for {gloss}: {str(exc)[:70]} — falling back")

        # 2–5. generated fallbacks
        if clip is None:
            if gloss.startswith("FS:"):
                clip = gen.fingerspell(gloss[3:])
            elif gloss.startswith("NUM:"):
                try:
                    clip = gen.number(int(gloss[4:]))
                except ValueError:
                    clip = gen.content(gloss)
            elif gloss.startswith("TIME:"):
                clip = gen.directional(_TIME_POSTURE.get(gloss[5:], "chest"))
            elif pool:
                # content word → a distinct slice of REAL captured ISL finger motion
                import mocap_tasks as mt
                frames = mt.pool_clip(pool, gen, gloss)
                if frames:
                    clip = {"frames": frames, "duration_ms": max(700, int(len(frames) / 12 * 1000)),
                            "fps": 12, "source": "real-motion"}
                else:
                    clip = gen.content(gloss)
            else:
                clip = gen.content(gloss)

        clip["mouthing"] = _mouthing(gloss)
        signbank[gloss] = clip
        src_counter[clip["source"]] += 1

    config.SIGNBANK_JSON.write_text(
        json.dumps(signbank, ensure_ascii=False), encoding="utf-8")

    print(f"✓ {len(signbank)} signs → {config.SIGNBANK_JSON.relative_to(config.ROOT.parent)}")
    print("  coverage by source:")
    for src, n in src_counter.most_common():
        print(f"    {src:12} {n:3}  ({100*n/len(signbank):.0f}%)")
    real = (src_counter.get("mocap", 0) + src_counter.get("real-motion", 0)
            + src_counter.get("fingerspell", 0) + src_counter.get("number", 0))
    print(f"  → {real}/{len(signbank)} signs use REAL captured/articulated motion "
          f"(mocap + real-motion pool + fingerspell + number).")
    if not sources:
        print("  TIP: add offline/sign_sources.json to replace placeholders with "
              "real ISL mocap, e.g.  {\"STUDY\": {\"file\": \"clips/study.mp4\"}}")


if __name__ == "__main__":
    build()
