"""
Stage 03 — Gloss
===============
Translate every Hindi segment into ordered ISL gloss tokens with Gemini, in a
SINGLE batched call so the model sees the whole story (consistent vocabulary)
and we never hit the free-tier RPM wall.

Key ISL choices encoded in the prompt:
  • SOV / TIME-TOPIC-COMMENT order, not Hindi word order.
  • Drop copulas (है/हैं/था), articles, conjunctions.
  • Proper nouns / names → "FS:NAME"  (fingerspelled in stage 04).
  • Numbers → "NUM:3"  so they map to number signs.
  • Keep tokens UPPERCASE and hyphen-joined (THANK-YOU).

Output: offline/build/gloss_timeline.json  — HAND-EDITABLE.
Edit the "gloss" arrays freely, then run stage 04+ again; this stage will NOT
overwrite your edits unless you pass --force.

Run:  .venv\\Scripts\\python.exe offline\\03_gloss.py [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config

load_dotenv()

_SYSTEM = """\
You are an expert Indian Sign Language (ISL) linguist and interpreter.
You will receive a Hindi children's moral story split into numbered segments,
each with the Hindi line and an English reference translation.

For EACH segment, produce an ordered list of ISL GLOSS tokens that a deaf
viewer would sign. Follow ISL grammar, NOT Hindi word order:

1. Order: TIME — TOPIC/SUBJECT — OBJECT — VERB. Question word goes LAST.
2. Drop: copulas (है, हैं, था, थे), articles (एक, यह, वह when not deictic),
   conjunctions (और, लेकिन, तो), and case markers (ने, को, से, का/के/की).
3. Keep: nouns, pronouns, main verbs, adjectives, adverbs, question words,
   negation (NOT).
4. Proper nouns / people's names  →  "FS:NAME"   (e.g. अंश → "FS:ANSH").
5. Numbers / counts               →  "NUM:n"      (e.g. तीसरी → "NUM:3").
6. Tokens are UPPERCASE; multi-word concepts hyphen-joined (THANK-YOU, TV,
   WATCH, STUDY, FRIEND, JUMP, FALL, HURT, LESSON, REAL, FAKE).
7. Prefer common, concrete ISL signs; collapse synonyms to one canonical token
   (use WATCH not SEE/VIEW; use HAPPY not GLAD).

Also classify each segment's EMOTION (how it should be performed on the face),
choosing exactly one of:
  neutral, happy, sad, questioning, excited, surprised, angry, fearful

Return ONLY a JSON array, one object per input segment, in the same order:
[{"id": 0, "gloss": ["TOKEN", ...], "emotion": "neutral"}, ...]
No markdown, no code fences, no commentary.
"""

_VALID_EMOTIONS = {"neutral", "happy", "sad", "questioning",
                   "excited", "surprised", "angry", "fearful"}


def _build_user_prompt(segments):
    lines = []
    for s in segments:
        ref = f"  (EN: {s['english_ref']})" if s.get("english_ref") else ""
        lines.append(f'{s["id"]}. HI: "{s["hindi"]}"{ref}')
    return (
        "Story segments:\n" + "\n".join(lines) +
        "\n\nReturn the JSON array of {id, gloss} now."
    )


def _parse(raw, n):
    raw = raw.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("`").strip()
    # Grab the outermost JSON array if the model wrapped it in prose.
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if m:
        raw = m.group(0)
    data = json.loads(raw)
    g_by_id, e_by_id = {}, {}
    for o in data:
        i = int(o["id"])
        g_by_id[i] = [str(t).upper().strip() for t in o.get("gloss", []) if t]
        emo = str(o.get("emotion", "neutral")).lower().strip()
        e_by_id[i] = emo if emo in _VALID_EMOTIONS else "neutral"
    return ([g_by_id.get(i, []) for i in range(n)],
            [e_by_id.get(i, "neutral") for i in range(n)])


def gloss(force=False):
    config.utf8_stdout()

    if config.GLOSS_JSON.exists() and not force:
        print(f"✓ {config.GLOSS_JSON.name} exists — keeping your edits. Use --force to regenerate.")
        return

    transcript = json.loads(config.TRANSCRIPT_JSON.read_text(encoding="utf-8"))
    segments = transcript["segments"]

    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY not set in .env")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite", temperature=0, max_retries=2,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )

    print(f"Glossing {len(segments)} segments in one batched call …")
    resp = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=_build_user_prompt(segments)),
    ])
    glosses, emotions = _parse(resp.content, len(segments))

    timeline = []
    for s, g, emo in zip(segments, glosses, emotions):
        timeline.append({
            "id": s["id"],
            "start": s["start"],
            "end": s["end"],
            "hindi": s["hindi"],
            "english_ref": s.get("english_ref", ""),
            "emotion": emo,        # <-- face expression for this segment
            "gloss": g,            # <-- edit me by hand if a sign is wrong
        })

    vocab = Counter(t for row in timeline for t in row["gloss"])
    out = {
        "video_id": config.VIDEO_ID,
        "segment_count": len(timeline),
        "unique_glosses": len(vocab),
        "vocab_frequency": dict(vocab.most_common()),
        "timeline": timeline,
    }
    config.GLOSS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    empty = sum(1 for r in timeline if not r["gloss"])
    print(f"✓ {len(timeline)} segments glossed → {config.GLOSS_JSON.relative_to(config.ROOT.parent)}")
    print(f"  unique glosses: {len(vocab)} | empty segments: {empty}")
    print("  top vocab:", ", ".join(f"{w}×{c}" for w, c in vocab.most_common(12)))
    print("\n  sample:")
    for r in timeline[:6]:
        print(f"   [{r['start']:6.2f}] {r['hindi'][:34]:34}  →  {' '.join(r['gloss'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate, discarding hand edits")
    gloss(**vars(ap.parse_args()))
