"""
SignBridge AI — Neo4j AuraDB Data Layer v2
===========================================
Graph schema
────────────
(:HindiWord {text: STRING})
    -[:MAPS_TO]->
(:ISLGloss {gloss: STRING})
    -[:HAS_GESTURE {emotion: STRING}]->
(:SkeletalCoordinates {
    coordinates_json: STRING   ← full-body bone quaternions + morph targets
})

Coordinate JSON format
──────────────────────
{
  "gesture" : "HOW",
  "emotion"  : "questioning",
  "duration_ms": 2500,
  "bones": {
    "BoneName": {"x": float, "y": float, "z": float, "w": float},
    ...
  },
  "morphTargets": {
    "eyebrowsRaised": float,   // 0.0–1.0
    "mouthSmile": float,
    "mouthFrown": float,
    "mouthOpen": float,
    "eyesNarrow": float,
    "eyesWide": float,
    "cheekPuff": float
  }
}
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver

load_dotenv()
log = logging.getLogger("signbridge.db")

_NEO4J_URI      = os.getenv("NEO4J_URI",      "")
_NEO4J_USERNAME = os.getenv("NEO4J_USERNAME",  "neo4j")
_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD",  "")

if not all([_NEO4J_URI, _NEO4J_PASSWORD]):
    raise RuntimeError("NEO4J_URI and NEO4J_PASSWORD must be set in .env")

_driver: Driver = GraphDatabase.driver(
    _NEO4J_URI, auth=(_NEO4J_USERNAME, _NEO4J_PASSWORD)
)


def verify_connection() -> None:
    _driver.verify_connectivity()
    log.info("Neo4j AuraDB connection verified ✓")


def close() -> None:
    _driver.close()
    log.info("Neo4j driver closed.")


# ─────────────────────────────────────────────────────────────────────────────
# Skeletal coordinate seed data
# Each entry contains full Mixamo-rig bone quaternions + facial morph targets.
# Quaternions are [x, y, z, w] stored as a dict for readability.
# ─────────────────────────────────────────────────────────────────────────────

def _q(x, y, z, w):
    return {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4), "w": round(w, 4)}


# ── Common rest pose for bones not driven by a gesture ──────────────────────
_REST = _q(0, 0, 0, 1)

# ── Morph target presets per emotion ────────────────────────────────────────
_MORPH = {
    "neutral":     {"eyebrowsRaised": 0.0, "mouthSmile": 0.0, "mouthFrown": 0.0,
                    "mouthOpen": 0.0, "eyesNarrow": 0.0, "eyesWide": 0.0, "cheekPuff": 0.0},
    "questioning": {"eyebrowsRaised": 0.9, "mouthSmile": 0.0, "mouthFrown": 0.1,
                    "mouthOpen": 0.25, "eyesNarrow": 0.0, "eyesWide": 0.5, "cheekPuff": 0.0},
    "excited":     {"eyebrowsRaised": 0.6, "mouthSmile": 0.85,"mouthFrown": 0.0,
                    "mouthOpen": 0.5, "eyesNarrow": 0.0, "eyesWide": 0.7, "cheekPuff": 0.2},
    "angry":       {"eyebrowsRaised": 0.0, "mouthSmile": 0.0, "mouthFrown": 0.7,
                    "mouthOpen": 0.15, "eyesNarrow": 0.8, "eyesWide": 0.0, "cheekPuff": 0.0},
    "happy":       {"eyebrowsRaised": 0.3, "mouthSmile": 0.9, "mouthFrown": 0.0,
                    "mouthOpen": 0.3, "eyesNarrow": 0.0, "eyesWide": 0.3, "cheekPuff": 0.15},
    "sad":         {"eyebrowsRaised": 0.2, "mouthSmile": 0.0, "mouthFrown": 0.65,
                    "mouthOpen": 0.0, "eyesNarrow": 0.3, "eyesWide": 0.0, "cheekPuff": 0.0},
}


def _build_coords(gesture: str, emotion: str, bones_override: dict,
                  duration_ms: int = 2500) -> str:
    """Build a full skeletal-coordinate JSON string."""
    base_bones = {
        # Spine chain
        "Hips"  : _REST, "Spine": _REST, "Spine1": _REST, "Spine2": _REST,
        "Neck"  : _REST, "Head" : _REST,
        # Left arm (rest)
        "LeftShoulder" : _REST, "LeftArm" : _REST,
        "LeftForeArm"  : _REST, "LeftHand": _REST,
        # Right arm — overridden per gesture
        "RightShoulder" : _q(0.05, -0.1, 0.0, 0.9937),
        "RightArm"      : _q(0.0,   0.0, 0.0, 1.0),
        "RightForeArm"  : _q(0.0,   0.0, 0.0, 1.0),
        "RightHand"     : _q(0.0,   0.0, 0.0, 1.0),
        # Right thumb
        "RightHandThumb1": _REST, "RightHandThumb2": _REST, "RightHandThumb3": _REST,
        # Right index
        "RightHandIndex1": _REST, "RightHandIndex2": _REST, "RightHandIndex3": _REST,
        # Right middle
        "RightHandMiddle1": _REST, "RightHandMiddle2": _REST, "RightHandMiddle3": _REST,
        # Right ring
        "RightHandRing1": _REST, "RightHandRing2": _REST, "RightHandRing3": _REST,
        # Right pinky
        "RightHandPinky1": _REST, "RightHandPinky2": _REST, "RightHandPinky3": _REST,
    }
    base_bones.update(bones_override)

    return json.dumps({
        "gesture"     : gesture,
        "emotion"     : emotion,
        "duration_ms" : duration_ms,
        "bones"       : base_bones,
        "morphTargets": _MORPH.get(emotion, _MORPH["neutral"]),
    }, ensure_ascii=False)


# ── Per-gesture bone overrides ───────────────────────────────────────────────

# YOU — right index finger points toward viewer
_BONES_YOU_NEUTRAL = {
    "RightShoulder"  : _q(0.05, -0.15, 0.02,  0.988),
    "RightArm"       : _q(0.0,   0.0,  0.55,  0.835),   # arm extends forward
    "RightForeArm"   : _q(0.0,   0.0,  0.0,   1.0),
    "RightHand"      : _q(0.0,  -0.1,  0.0,   0.995),
    # Index extended, rest curled
    "RightHandIndex1": _q(0.0,   0.0,  0.0,   1.0),
    "RightHandIndex2": _q(0.0,   0.0,  0.0,   1.0),
    "RightHandIndex3": _q(0.0,   0.0,  0.0,   1.0),
    "RightHandMiddle1": _q(0.5,  0.0,  0.0,   0.866),   # curled
    "RightHandMiddle2": _q(0.5,  0.0,  0.0,   0.866),
    "RightHandRing1"  : _q(0.5,  0.0,  0.0,   0.866),
    "RightHandPinky1" : _q(0.5,  0.0,  0.0,   0.866),
}

# HOW (neutral) — open palm facing up, moderate arm raise
_BONES_HOW_NEUTRAL = {
    "RightShoulder"  : _q(0.1,  -0.25, 0.0,  0.963),
    "RightArm"       : _q(0.38,  0.0,  0.0,  0.925),   # raises ~45°
    "RightForeArm"   : _q(0.18,  0.0,  0.0,  0.984),
    "RightHand"      : _q(0.0,   0.3,  0.0,  0.954),   # supinate palm-up
    # All fingers gently spread (near identity)
    "RightHandThumb1" : _q(0.1, 0.2, 0.0, 0.975),
    "RightHandIndex1" : _q(0.0, 0.0, 0.0, 1.0),
    "RightHandMiddle1": _q(0.0, 0.0, 0.0, 1.0),
    "RightHandRing1"  : _q(0.0, 0.0, 0.0, 1.0),
    "RightHandPinky1" : _q(0.05,0.0, 0.0, 0.999),
}

# HOW (questioning) — same raise but exaggerated wrist + fingers spread wider
_BONES_HOW_QUESTIONING = {
    "RightShoulder"  : _q(0.12, -0.30, 0.0,  0.946),
    "RightArm"       : _q(0.45,  0.0,  0.0,  0.893),
    "RightForeArm"   : _q(0.25,  0.0,  0.0,  0.968),
    "RightHand"      : _q(0.0,   0.40, 0.0,  0.917),
    "RightHandThumb1" : _q(0.15, 0.25, 0.0,  0.956),
    "RightHandIndex1" : _q(-0.05,0.0,  0.0,  0.999),
    "RightHandMiddle1": _q(-0.05,0.0,  0.0,  0.999),
    "RightHandRing1"  : _q(-0.05,0.0,  0.0,  0.999),
    "RightHandPinky1" : _q(-0.08,0.0,  0.0,  0.997),
}

# THANK-YOU — flat hand touches chin, moves forward
_BONES_THANKYOU_NEUTRAL = {
    "RightShoulder"  : _q(0.08, -0.18, 0.0,  0.980),
    "RightArm"       : _q(0.55,  0.0,  0.0,  0.835),
    "RightForeArm"   : _q(0.35,  0.0,  0.0,  0.937),
    "RightHand"      : _q(0.0,  -0.12, 0.0,  0.993),
    # All fingers extended and together
    "RightHandThumb1" : _q(0.0, 0.15, 0.0, 0.989),
    "RightHandIndex1" : _q(0.0, 0.0,  0.0, 1.0),
    "RightHandMiddle1": _q(0.0, 0.0,  0.0, 1.0),
    "RightHandRing1"  : _q(0.0, 0.0,  0.0, 1.0),
    "RightHandPinky1" : _q(0.0, 0.0,  0.0, 1.0),
}

# NAME — N-handshape
_BONES_NAME_NEUTRAL = {
    "RightShoulder"  : _q(0.06, -0.12, 0.0,  0.991),
    "RightArm"       : _q(0.28,  0.0,  0.0,  0.960),
    "RightForeArm"   : _q(0.20,  0.0,  0.0,  0.980),
    "RightHand"      : _q(0.0,   0.1,  0.0,  0.995),
    # Index + middle extended; rest curled
    "RightHandIndex1" : _q(0.0, 0.0, 0.0, 1.0),
    "RightHandIndex2" : _q(0.0, 0.0, 0.0, 1.0),
    "RightHandMiddle1": _q(0.0, 0.0, 0.0, 1.0),
    "RightHandMiddle2": _q(0.0, 0.0, 0.0, 1.0),
    "RightHandRing1"  : _q(0.5, 0.0, 0.0, 0.866),
    "RightHandRing2"  : _q(0.45,0.0, 0.0, 0.893),
    "RightHandPinky1" : _q(0.55,0.0, 0.0, 0.835),
    "RightHandPinky2" : _q(0.45,0.0, 0.0, 0.893),
}

# ARE — A-handshape (fist)
_BONES_ARE_NEUTRAL = {
    "RightShoulder"  : _q(0.04, -0.08, 0.0,  0.996),
    "RightArm"       : _q(0.20,  0.0,  0.0,  0.980),
    "RightForeArm"   : _q(0.12,  0.0,  0.0,  0.993),
    "RightHand"      : _q(0.0,   0.0,  0.0,  1.0),
    # All fingers curled (fist)
    "RightHandThumb1" : _q(0.2,  0.1,  0.0,  0.974),
    "RightHandIndex1" : _q(0.55, 0.0,  0.0,  0.835),
    "RightHandIndex2" : _q(0.5,  0.0,  0.0,  0.866),
    "RightHandIndex3" : _q(0.45, 0.0,  0.0,  0.893),
    "RightHandMiddle1": _q(0.55, 0.0,  0.0,  0.835),
    "RightHandMiddle2": _q(0.5,  0.0,  0.0,  0.866),
    "RightHandRing1"  : _q(0.55, 0.0,  0.0,  0.835),
    "RightHandRing2"  : _q(0.5,  0.0,  0.0,  0.866),
    "RightHandPinky1" : _q(0.5,  0.0,  0.0,  0.866),
    "RightHandPinky2" : _q(0.45, 0.0,  0.0,  0.893),
}


# ── Seed table ───────────────────────────────────────────────────────────────
# (hindi_word, isl_gloss, emotion, bones_dict)

_SEED: list[tuple[str, str, str, dict]] = [
    ("आप",      "YOU",       "neutral",     _BONES_YOU_NEUTRAL),
    ("आप",      "YOU",       "questioning", _BONES_YOU_NEUTRAL),   # same for YOU
    ("कैसे",    "HOW",       "neutral",     _BONES_HOW_NEUTRAL),
    ("कैसे",    "HOW",       "questioning", _BONES_HOW_QUESTIONING),
    ("हैं",     "ARE",       "neutral",     _BONES_ARE_NEUTRAL),
    ("हैं",     "ARE",       "questioning", _BONES_ARE_NEUTRAL),
    ("धन्यवाद", "THANK-YOU", "neutral",     _BONES_THANKYOU_NEUTRAL),
    ("धन्यवाद", "THANK-YOU", "happy",       _BONES_THANKYOU_NEUTRAL),
    ("नाम",     "NAME",      "neutral",     _BONES_NAME_NEUTRAL),
    ("नाम",     "NAME",      "questioning", _BONES_NAME_NEUTRAL),
]

_SEED_WORDS = list({(h, g) for h, g, _, _ in _SEED})   # unique (hindi, gloss) pairs


# ─────────────────────────────────────────────────────────────────────────────
# Schema init
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Wipe → constraints → seed. Destructive — dev only."""
    with _driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        log.info("Database wiped.")
        for cypher in [
            "CREATE CONSTRAINT hindi_word_unique IF NOT EXISTS FOR (w:HindiWord)          REQUIRE w.text  IS UNIQUE",
            "CREATE CONSTRAINT isl_gloss_unique   IF NOT EXISTS FOR (g:ISLGloss)           REQUIRE g.gloss IS UNIQUE",
        ]:
            s.run(cypher)
        log.info("Constraints created.")

        # HindiWord → ISLGloss edges
        s.run(
            "UNWIND $pairs AS p MERGE (w:HindiWord {text:p[0]}) MERGE (g:ISLGloss {gloss:p[1]}) MERGE (w)-[:MAPS_TO]->(g)",
            pairs=_SEED_WORDS,
        )
        log.info("Seeded %d HindiWord→ISLGloss pairs.", len(_SEED_WORDS))

        # SkeletalCoordinates nodes
        for hindi, gloss, emotion, bones in _SEED:
            coords_json = _build_coords(gloss, emotion, bones)
            s.run(
                """
                MATCH (g:ISLGloss {gloss:$gloss})
                CREATE (sc:SkeletalCoordinates {coordinates_json:$cj})
                MERGE (g)-[:HAS_GESTURE {emotion:$emotion}]->(sc)
                """,
                gloss=gloss, emotion=emotion, cj=coords_json,
            )
        log.info("Seeded %d SkeletalCoordinates nodes.", len(_SEED))

    log.info("Database initialised successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# Fast lookup
# ─────────────────────────────────────────────────────────────────────────────

def get_glosses_for_hindi(text: str) -> list[str]:
    """
    Offline fallback for Hindi→ISL when the LLM is unavailable: split the text
    into words and resolve each via the (:HindiWord)-[:MAPS_TO]->(:ISLGloss)
    edges already in the graph. Returns glosses in source order (unknown words
    are skipped). Drops common Hindi particles/copulas to mimic ISL gloss.
    """
    import re
    _DROP = {"है", "हैं", "था", "थे", "थी", "का", "की", "के", "में", "पर",
             "को", "ने", "और", "एक", "यह", "वह"}
    words = [w for w in re.split(r"[\s।,.?!]+", text or "") if w and w not in _DROP]
    if not words:
        return []
    with _driver.session() as s:
        rows = s.run(
            """
            UNWIND $words AS w
            MATCH (h:HindiWord {text:w})-[:MAPS_TO]->(g:ISLGloss)
            RETURN w AS word, collect(g.gloss)[0] AS gloss
            """,
            words=words,
        ).data()
    found = {r["word"]: r["gloss"] for r in rows if r.get("gloss")}
    return [found[w] for w in words if w in found]


def upsert_gesture_sequence(
    hindi_word: str | None,
    gloss: str,
    emotion: str,
    frames: list[dict[str, dict[str, float]]],
    duration_ms: int,
    fps: int = 12,
) -> None:
    """
    Insert (or replace) a MULTI-FRAME motion-capture clip for (gloss, emotion).

    `frames` is a list of bone dicts: [{ "RightArm": {x,y,z,w}, ... }, ...]
    produced by mocap_ingest.py. Optionally links a HindiWord → ISLGloss too.

    Stored coordinates_json shape (consumed by renderer.js sampleFrames):
        { "gesture", "emotion", "duration_ms", "fps", "frames": [ {bone:{x,y,z,w}} ] }
    """
    coords_json = json.dumps(
        {
            "gesture":     gloss,
            "emotion":     emotion,
            "duration_ms": int(duration_ms),
            "fps":         int(fps),
            "frames":      frames,
        },
        ensure_ascii=False,
    )

    with _driver.session() as s:
        if hindi_word:
            s.run(
                "MERGE (w:HindiWord {text:$h}) MERGE (g:ISLGloss {gloss:$g}) "
                "MERGE (w)-[:MAPS_TO]->(g)",
                h=hindi_word, g=gloss,
            )
        # Replace any existing clip for this exact (gloss, emotion)
        s.run(
            """
            MERGE (g:ISLGloss {gloss:$g})
            WITH g
            OPTIONAL MATCH (g)-[r:HAS_GESTURE {emotion:$emo}]->(old:SkeletalCoordinates)
            DETACH DELETE old
            WITH g
            CREATE (sc:SkeletalCoordinates {coordinates_json:$cj})
            MERGE (g)-[:HAS_GESTURE {emotion:$emo}]->(sc)
            """,
            g=gloss, emo=emotion, cj=coords_json,
        )
    log.info("Upserted clip %s/%s — %d frames, %dms", gloss, emotion, len(frames), duration_ms)


def get_gesture_data(isl_gloss: str, emotion: str) -> dict[str, Any] | None:
    """
    Return parsed coordinate dict for (gloss, emotion).
    Falls back to 'neutral' if no emotion-specific entry exists.
    """
    for emo in (emotion, "neutral"):
        with _driver.session() as s:
            rec = s.run(
                """
                MATCH (g:ISLGloss {gloss:$gloss})-[:HAS_GESTURE {emotion:$emo}]->(sc:SkeletalCoordinates)
                RETURN sc.coordinates_json AS cj LIMIT 1
                """,
                gloss=isl_gloss, emo=emo,
            ).single()
        if rec:
            try:
                return json.loads(rec["cj"])
            except json.JSONDecodeError:
                return None
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    try:
        verify_connection()
        init_db()
        for gloss, emo in [("HOW", "questioning"), ("YOU", "neutral"), ("THANK-YOU", "happy")]:
            d = get_gesture_data(gloss, emo)
            bones_count = len(d["bones"]) if d else 0
            print(f"  {gloss}/{emo}: {bones_count} bones, morph={d['morphTargets'] if d else None}")
    finally:
        close()
