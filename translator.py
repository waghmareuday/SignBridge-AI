"""
SignBridge AI — LangGraph Translation Pipeline v2
==================================================
Three nodes:

  Node A — Context Window
    Merges the previous 60-second hindi_text chunk with the current one
    so sentences that span chunk boundaries aren't broken mid-word.

  Node B — Gemini ISL Translator
    Uses Gemini 2.0 Flash to convert the merged Hindi text into an ordered
    list of ISL Gloss tokens following Subject-Object-Verb / Time-Topic-Comment
    grammar, dropping copulas and articles as per ISL rules.

  Node C — Neo4j Retriever
    For each gloss token + the detected emotion, queries SkeletalCoordinates
    from AuraDB and assembles a chronological animation payload.

Output (dict) — sent to renderer via /ws/renderer WebSocket:
{
  "type"             : "isl_animation",
  "timestamp_start"  : float,
  "timestamp_end"    : float,
  "source_hindi"     : str,
  "emotion"          : str,
  "isl_glosses"      : [str, ...],
  "skeletal_sequence": [
    {
      "order"      : int,
      "gloss"      : str,
      "found"      : bool,
      "duration_ms": int,
      "bones"      : {boneName: {x,y,z,w}, ...},   # null if not found
      "morphTargets": {name: float, ...}             # null if not found
    },
    ...
  ]
}
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

import db

load_dotenv()

# Force UTF-8 output on Windows (avoids cp1252 emoji crashes)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

log = logging.getLogger("signbridge.translator")

# ─────────────────────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────────────────────

_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if not _GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is not set in .env")

_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",   # 2.0-* models now have 0 free-tier quota; 2.5-flash-lite has the highest free RPM
    google_api_key=_GOOGLE_API_KEY,
    temperature=0,
    max_retries=0,                   # fail fast on 429 → instant graph fallback (no ~48s backoff hang)
)


# ─────────────────────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────────────────────

class ISLState(TypedDict):
    # Inputs
    prev_hindi       : str
    current_hindi    : str
    emotion          : str
    timestamp_start  : float
    timestamp_end    : float

    # Node A output
    merged_hindi     : str

    # Node B output
    isl_glosses      : list[str]

    # Node C output
    skeletal_sequence: list[dict[str, Any]]


# ─────────────────────────────────────────────────────────────────────────────
# Node A — Context Window
# ─────────────────────────────────────────────────────────────────────────────

async def context_window_node(state: ISLState) -> dict:
    """
    Merge the previous chunk's text with the current one.
    Strategy: keep the LAST sentence fragment of prev_hindi (anything after
    the last full-stop / ? / !) and prepend it to current_hindi.
    """
    prev    = (state["prev_hindi"] or "").strip()
    current = (state["current_hindi"] or "").strip()

    if not prev:
        merged = current
    else:
        # Extract trailing incomplete sentence from previous chunk
        # Split on Hindi punctuation (।) or ASCII . ? !
        fragments = re.split(r"[।.?!]", prev)
        tail = fragments[-1].strip() if fragments else ""
        merged = (f"{tail} {current}").strip() if tail else current

    log.info("Node A (Context Window): merged text len=%d chars", len(merged))
    return {"merged_hindi": merged}


# ─────────────────────────────────────────────────────────────────────────────
# Node B — Gemini ISL Translator
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert Indian Sign Language (ISL) linguist.
Convert the Hindi text I provide into an ordered list of ISL Gloss tokens.

Rules:
1. Use SUBJECT-OBJECT-VERB (SOV) or TIME-TOPIC-COMMENT order — NOT Hindi word order.
2. Drop: articles (एक, यह, वह), copulas (हैं, है, था), conjunctions (और, लेकिन).
3. Keep: nouns, pronouns, verbs, adjectives, question words.
4. Capitalise every gloss token (e.g. YOU, HOW, NAME, THANK-YOU).
5. Output ONLY a JSON array of strings — no explanation, no markdown, no code fences.

Example:
Hindi: "आप कैसे हैं?"
Output: ["YOU","HOW"]

Hindi: "आपका नाम क्या है?"
Output: ["YOUR","NAME","WHAT"]
"""

async def gemini_isl_node(state: ISLState) -> dict:
    text = state["merged_hindi"]
    if not text:
        log.info("Node B: empty text — skipping")
        return {"isl_glosses": []}

    log.info("Node B (Gemini): translating '%s...'", text[:60])
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"Hindi: \"{text}\"\nOutput:"),
    ]

    glosses: list[str] = []
    try:
        response = await _llm.ainvoke(messages)
        raw = response.content.strip()

        # Strip stray markdown code fences if model adds them
        raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("```").strip()

        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("Expected a JSON array")
        glosses = [str(g).upper().strip() for g in parsed if g]
        log.info("Node B: ISL glosses (Gemini) = %s", glosses)

    except Exception as exc:
        log.warning("Node B: Gemini unavailable (%s) — using graph fallback.",
                    str(exc)[:120])

    # Fallback: resolve glosses straight from the (:HindiWord)-[:MAPS_TO]->(:ISLGloss)
    # graph so the avatar still signs known vocabulary when the LLM is down.
    if not glosses:
        glosses = await asyncio.to_thread(db.get_glosses_for_hindi, text)
        log.info("Node B: ISL glosses (graph fallback) = %s", glosses)

    return {"isl_glosses": glosses}


# ─────────────────────────────────────────────────────────────────────────────
# Node C — Neo4j Retriever
# ─────────────────────────────────────────────────────────────────────────────

async def neo4j_retriever_node(state: ISLState) -> dict:
    glosses = state["isl_glosses"]
    emotion = state["emotion"]
    log.info("Node C (Neo4j): retrieving %d glosses | emotion=%s", len(glosses), emotion)

    sequence = []
    for i, gloss in enumerate(glosses):
        coords = await asyncio.to_thread(db.get_gesture_data, gloss, emotion)

        entry: dict[str, Any] = {
            "order"      : i,
            "gloss"      : gloss,
            "found"      : coords is not None,
            "duration_ms": coords.get("duration_ms", 2500) if coords else 2000,
            "frames"     : coords.get("frames")       if coords else None,  # multi-frame mocap clip
            "bones"      : coords.get("bones")        if coords else None,  # legacy static pose
            "morphTargets": coords.get("morphTargets") if coords else None,
        }
        nframes = len(coords["frames"]) if (coords and coords.get("frames")) else 0
        nbones  = len(coords["bones"])  if (coords and coords.get("bones"))  else 0
        log.info("  [%d] %s/%s → %s (%d frames / %d static bones)",
                 i, gloss, emotion,
                 "found" if coords else "NOT FOUND", nframes, nbones)
        sequence.append(entry)

    return {"skeletal_sequence": sequence}


# ─────────────────────────────────────────────────────────────────────────────
# Build graph
# ─────────────────────────────────────────────────────────────────────────────

_graph = (
    StateGraph(ISLState)
    .add_node("context_window",    context_window_node)
    .add_node("gemini_translator", gemini_isl_node)
    .add_node("neo4j_retriever",   neo4j_retriever_node)
    .set_entry_point("context_window")
    .add_edge("context_window",    "gemini_translator")
    .add_edge("gemini_translator", "neo4j_retriever")
    .add_edge("neo4j_retriever",   END)
    .compile()
)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

async def run_translator(
    prev_hindi      : str,
    current_hindi   : str,
    emotion         : str,
    timestamp_start : float,
    timestamp_end   : float,
) -> dict[str, Any]:
    """
    Run the full A→B→C pipeline and return the renderer-ready payload.
    """
    initial: ISLState = {
        "prev_hindi"       : prev_hindi,
        "current_hindi"    : current_hindi,
        "emotion"          : emotion,
        "timestamp_start"  : timestamp_start,
        "timestamp_end"    : timestamp_end,
        "merged_hindi"     : "",
        "isl_glosses"      : [],
        "skeletal_sequence": [],
    }

    final: ISLState = await _graph.ainvoke(initial)

    return {
        "type"             : "isl_animation",
        "timestamp_start"  : timestamp_start,
        "timestamp_end"    : timestamp_end,
        "source_hindi"     : current_hindi,
        "emotion"          : emotion,
        "isl_glosses"      : final["isl_glosses"],
        "skeletal_sequence": final["skeletal_sequence"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    async def _test():
        tests = [
            {
                "prev_hindi"    : "",
                "current_hindi" : "आप कैसे हैं?",
                "emotion"       : "questioning",
                "timestamp_start": 0.0,
                "timestamp_end"  : 15.0,
            },
            {
                "prev_hindi"    : "आप कैसे हैं?",
                "current_hindi" : "आपका नाम क्या है। धन्यवाद",
                "emotion"       : "neutral",
                "timestamp_start": 15.0,
                "timestamp_end"  : 75.0,
            },
        ]
        for t in tests:
            print(f"\n{'='*60}")
            result = await run_translator(**t)
            print(f"Glosses : {result['isl_glosses']}")
            print(f"Sequence: {len(result['skeletal_sequence'])} gestures")
            for g in result["skeletal_sequence"]:
                bone_count = len(g["bones"]) if g["bones"] else 0
                print(f"  [{g['order']}] {g['gloss']}: found={g['found']} bones={bone_count}")

    asyncio.run(_test())
