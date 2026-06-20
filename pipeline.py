"""
SignBridge AI — LangGraph ISL Translation Pipeline
====================================================
Two-node graph:

  [grammar_agent]  ──►  [retrieval_agent]  ──►  END

  Node 1 · Grammar Agent
      • Receives Hindi text + emotion from the WebSocket handler.
      • Calls Google Gemini via langchain-google-genai.
      • Returns a strict ISL gloss sequence (e.g. ["YOU", "HOW"]).
        ISL grammar rule: Subject-Object-Verb / Time-Topic-Comment.
        Copula verbs ("हैं", "है") are dropped; only content signs remain.

  Node 2 · Retrieval Agent
      • Receives the gloss list + emotion.
      • Calls db.get_gesture_data(gloss, emotion) for each gloss
        (in a thread so Neo4j I/O doesn't block the event loop).
      • Compiles a chronological timeline payload and returns it.

Public API
----------
  run_pipeline(hindi_text, emotion) -> dict   (async)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

import db

log = logging.getLogger("signbridge.pipeline")

# ---------------------------------------------------------------------------
# Gemini model
# ---------------------------------------------------------------------------

_GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
if not _GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is not set. Add it to your .env file.")

_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",      # 2.0-* have 0 free quota now; 2.5-flash-lite has highest free RPM
    google_api_key=_GOOGLE_API_KEY,
    temperature=0,                      # deterministic grammar conversion
)

# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class ISLState(TypedDict):
    hindi_text:  str               # raw Deepgram transcript, e.g. "आप कैसे हैं?"
    emotion:     str               # emotion label, e.g. "questioning"
    isl_glosses: list[str]         # after Node 1: ["YOU", "HOW"]
    timeline:    list[dict[str, Any]]   # after Node 2: per-gloss gesture payloads


# ---------------------------------------------------------------------------
# Node 1 — Grammar Agent
# ---------------------------------------------------------------------------

_GRAMMAR_SYSTEM_PROMPT = """You are an Indian Sign Language (ISL) grammar expert.

Rules:
1. ISL follows Subject-Object-Verb (SOV) or Time-Topic-Comment order.
2. Output ONLY the ISL gloss words in UPPERCASE, space-separated.
3. Drop copula verbs (हैं, है, था, थे) — they are not signed.
4. Drop articles and pure grammatical particles (का, की, के, में, पर, को, ने).
5. Wh-question words (कैसे, क्या, कहाँ, कब, कौन) go to the END of the gloss sequence.
6. Never add explanations or punctuation — output the gloss sequence only.

Examples:
  Input : "आप कैसे हैं?"    →  YOU HOW
  Input : "आपका नाम क्या है?"  →  YOUR NAME WHAT
  Input : "धन्यवाद"           →  THANK-YOU
  Input : "मैं ठीक हूँ"       →  I FINE
"""


async def grammar_agent(state: ISLState) -> dict[str, Any]:
    """
    Call Gemini to convert Hindi → ISL gloss sequence.
    Returns updated state dict with `isl_glosses` populated.
    """
    hindi = state["hindi_text"]
    log.info("🧠 Grammar Agent  ← '%s'", hindi)

    prompt = (
        f"Convert the following Hindi sentence to ISL gloss:\n\n"
        f"Input: \"{hindi}\"\n"
        f"Output:"
    )

    messages = [
        HumanMessage(content=_GRAMMAR_SYSTEM_PROMPT + "\n\n" + prompt)
    ]

    response = await _llm.ainvoke(messages)
    raw_output: str = response.content.strip()

    # Sanitise: keep only uppercase letters, hyphens, spaces
    clean = re.sub(r"[^A-Z\- ]+", "", raw_output.upper()).strip()
    glosses: list[str] = [g.strip() for g in clean.split() if g.strip()]

    log.info("🤟 ISL Glosses: %s", glosses)
    return {"isl_glosses": glosses}


# ---------------------------------------------------------------------------
# Node 2 — Retrieval Agent
# ---------------------------------------------------------------------------

async def retrieval_agent(state: ISLState) -> dict[str, Any]:
    """
    For every gloss in `isl_glosses`, fetch gesture coordinates from Neo4j
    using the detected emotion. Compile into a chronological timeline list.

    Each timeline entry:
    {
        "order":       int,
        "gloss":       str,
        "emotion":     str,
        "found":       bool,
        "coordinates": dict | null
    }
    """
    glosses = state["isl_glosses"]
    emotion = state["emotion"]
    log.info("🗄️  Retrieval Agent  gloss=%s  emotion=%s", glosses, emotion)

    async def fetch_one(order: int, gloss: str) -> dict[str, Any]:
        coords = await asyncio.to_thread(db.get_gesture_data, gloss, emotion)

        # Fallback: if no emotion-specific coords, try "neutral"
        if coords is None and emotion != "neutral":
            coords = await asyncio.to_thread(db.get_gesture_data, gloss, "neutral")
            used_emotion = "neutral (fallback)"
        else:
            used_emotion = emotion

        if coords:
            landmark_count = len(coords.get("landmarks", []))
            log.info(
                "  📐 [%d] %s/%s → %d landmarks",
                order, gloss, used_emotion, landmark_count,
            )
        else:
            log.info("  ⚠️  [%d] %s → no gesture data in DB", order, gloss)

        return {
            "order":       order,
            "gloss":       gloss,
            "emotion":     used_emotion,
            "found":       coords is not None,
            "coordinates": coords,
        }

    # Run all DB lookups concurrently
    tasks = [fetch_one(i, g) for i, g in enumerate(glosses)]
    timeline: list[dict[str, Any]] = await asyncio.gather(*tasks)

    # Restore chronological order (gather preserves insertion order, but be safe)
    timeline.sort(key=lambda e: e["order"])

    log.info("📦 Timeline compiled — %d gestures.", len(timeline))
    return {"timeline": timeline}


# ---------------------------------------------------------------------------
# Build & compile the LangGraph
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    g = StateGraph(ISLState)
    g.add_node("grammar_agent",   grammar_agent)
    g.add_node("retrieval_agent", retrieval_agent)
    g.set_entry_point("grammar_agent")
    g.add_edge("grammar_agent",   "retrieval_agent")
    g.add_edge("retrieval_agent", END)
    return g.compile()


_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public async entry-point
# ---------------------------------------------------------------------------

async def run_pipeline(hindi_text: str, emotion: str) -> dict[str, Any]:
    """
    Run the full Grammar → Retrieval pipeline and return a structured payload
    ready to be JSON-serialised and sent over the WebSocket.

    Return shape
    ------------
    {
        "type":         "isl_timeline",
        "source_hindi": str,
        "emotion":      str,
        "glosses":      [str, ...],
        "gestures":     [
            { "order": int, "gloss": str, "emotion": str,
              "found": bool, "coordinates": dict | null },
            ...
        ]
    }
    """
    initial: ISLState = {
        "hindi_text":  hindi_text,
        "emotion":     emotion,
        "isl_glosses": [],
        "timeline":    [],
    }

    final_state: ISLState = await _graph.ainvoke(initial)

    return {
        "type":         "isl_timeline",
        "source_hindi": hindi_text,
        "emotion":      emotion,
        "glosses":      final_state["isl_glosses"],
        "gestures":     final_state["timeline"],
    }


# ---------------------------------------------------------------------------
# Smoke-test (python pipeline.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    # Force UTF-8 output so Hindi + emoji don't crash Windows cp1252 terminals
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    async def _test():
        tests = [
            ("\u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?",      "questioning"),
            ("\u0927\u0928\u094d\u092f\u0935\u093e\u0926",                      "neutral"),
            ("\u0906\u092a\u0915\u093e \u0928\u093e\u092e \u0915\u094d\u092f\u093e \u0939\u0948?", "questioning"),
        ]
        for i, (hindi, emo) in enumerate(tests):
            if i > 0:
                print("  (waiting 6s between calls to respect free-tier rate limits...)")
                await asyncio.sleep(6)
            print(f"\n{'--'*30}")
            print(f"Input : '{hindi}'  |  Emotion: {emo}")
            result = await run_pipeline(hindi, emo)
            print(json.dumps(result, ensure_ascii=False, indent=2))

    asyncio.run(_test())
