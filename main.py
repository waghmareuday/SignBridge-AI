"""
SignBridge AI — FastAPI Backend v2.1
=====================================
WebSocket endpoints:
  /ws/audio    — Receives PCM audio chunks from the Chrome extension content.js
                 Protocol:
                   JSON {"type":"chunk_start", "timestamp_offset":N, "duration":N}
                   <binary PCM Int16 LE 16kHz>
                   JSON {"type":"chunk_end"}
                 Uses Deepgram REST (pre-recorded) API for each chunk — avoids
                 the event-loop threading bugs of the streaming WS client.
                 Runs Wav2Vec2 emotion classifier in parallel via asyncio.gather.
                 Sends INITIAL_READY after first chunk.
                 Pushes ISL animation packet to /ws/renderer queue.

  /ws/renderer — Sends ISL skeletal-coordinate packets to sidepanel renderer.js
"""

import asyncio
import io
import json
import logging
import os
import struct
import wave
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from deepgram import (
    DeepgramClient, DeepgramClientOptions, PrerecordedOptions,
    LiveOptions, LiveTranscriptionEvents,
)

# Emotion classification is optional — the backend runs fine without torch/
# transformers installed (emotion simply defaults to "neutral"). This keeps the
# heavy ML stack from being required just to verify the avatar pipeline.
try:
    from transformers import pipeline as hf_pipeline
except Exception:
    hf_pipeline = None

import db
from translator import run_translator

# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("signbridge")

DEEPGRAM_API_KEY: str = os.getenv("DEEPGRAM_API_KEY", "")
if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY is not set in .env")

# ─────────────────────────────────────────────────────────────────────────────
# Shared async queue: audio handler → renderer handler
# ─────────────────────────────────────────────────────────────────────────────

_renderer_queue: asyncio.Queue = asyncio.Queue(maxsize=64)

# ─────────────────────────────────────────────────────────────────────────────
# Emotion model (loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

EMOTION_MODEL_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
emotion_classifier = None


def _load_emotion_model():
    if hf_pipeline is None:
        log.warning("transformers/torch not installed — emotion detection disabled "
                    "(defaulting to 'neutral'). Avatar pipeline runs normally.")
        return None
    log.info("Loading emotion model…")
    try:
        clf = hf_pipeline(
            task="audio-classification",
            model=EMOTION_MODEL_ID,
            device=-1,
            top_k=1,
        )
        log.info("Emotion model ready.")
        return clf
    except Exception as exc:
        log.warning("Emotion model failed to load (%s) — defaulting to 'neutral'.", exc)
        return None


def classify_emotion(pcm_bytes: bytes, sr: int = 16_000) -> str:
    if emotion_classifier is None or len(pcm_bytes) < 512:
        return "neutral"
    try:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        res = emotion_classifier({"array": samples, "sampling_rate": sr})
        return (res[0]["label"] if res else "neutral").lower()
    except Exception as exc:
        log.warning("Emotion error: %s", exc)
        return "neutral"


# ─────────────────────────────────────────────────────────────────────────────
# Deepgram REST transcription (async-safe, no threading issues)
# ─────────────────────────────────────────────────────────────────────────────

def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16_000) -> bytes:
    """Wrap raw Int16 PCM in a WAV container so Deepgram REST can parse it."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)        # 16-bit = 2 bytes per sample
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


async def transcribe_chunk(pcm_bytes: bytes) -> str:
    """Send one PCM chunk to Deepgram pre-recorded API and return the transcript."""
    if not pcm_bytes:
        return ""
    try:
        dg = DeepgramClient(
            DEEPGRAM_API_KEY,
            DeepgramClientOptions(verbose=logging.WARNING),
        )
        wav_bytes = await asyncio.to_thread(_pcm_to_wav, pcm_bytes)
        source = {"buffer": wav_bytes, "mimetype": "audio/wav"}
        options = PrerecordedOptions(
            model="nova-3",
            language="hi",
            smart_format=True,
            punctuate=True,
        )
        response = await dg.listen.asyncrest.v("1").transcribe_file(source, options)
        # Navigate the response object safely
        alts = (
            response
            .results
            .channels[0]
            .alternatives
        )
        return alts[0].transcript.strip() if alts else ""
    except Exception as exc:
        log.error("Deepgram transcription error: %s", exc)
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global emotion_classifier
    await asyncio.to_thread(db.verify_connection)

    # Load the (large) emotion model in the BACKGROUND so the server starts
    # serving WebSockets immediately instead of blocking on a ~1GB download.
    async def _bg_load_emotion():
        global emotion_classifier
        emotion_classifier = await asyncio.to_thread(_load_emotion_model)
    asyncio.create_task(_bg_load_emotion())

    log.info("SignBridge AI ready (emotion model loads in background).")
    yield
    emotion_classifier = None
    await asyncio.to_thread(db.close)


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SignBridge AI",
    description="Hindi YouTube audio → ISL skeletal coords",
    version="2.1.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────────────────────
# /ws/audio
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/audio")
async def ws_audio(websocket: WebSocket):
    """
    Ultra-low-latency path: forwards the incoming PCM straight into a Deepgram
    *live* (streaming) connection. Interim transcripts are pushed for instant
    on-screen display; once an utterance ends (speech_final or sentence
    punctuation) we run emotion + the ISL translator on the full phrase.
    """
    await websocket.accept()
    client = websocket.client.host if websocket.client else "unknown"
    log.info("Audio WS connected (streaming): %s", client)

    state = {"prev_text": "", "acc_text": "", "pcm": bytearray(), "ready": False}

    # keepalive prevents Deepgram from closing the live socket during pauses
    dg = DeepgramClient(DEEPGRAM_API_KEY,
                        DeepgramClientOptions(options={"keepalive": "true"}))
    dg_conn = dg.listen.asyncwebsocket.v("1")

    async def on_open(self_, *a, **k):
        log.info("Deepgram live connection open")

    async def on_error(self_, error=None, **k):
        log.error("Deepgram live error: %s", error)

    async def on_transcript(self_, result=None, **k):
        if result is None:
            return
        try:
            text = (result.channel.alternatives[0].transcript or "").strip()
        except (AttributeError, IndexError):
            return
        if not text:
            return

        # Interim → live transcript display only (no translation)
        if not getattr(result, "is_final", False):
            await websocket.send_text(json.dumps(
                {"type": "transcript_partial", "hindi_text": text}, ensure_ascii=False))
            return

        if not state["ready"]:
            await websocket.send_text(json.dumps({"type": "INITIAL_READY"}))
            state["ready"] = True

        # Accumulate finalized segments until the utterance ends
        state["acc_text"] = (state["acc_text"] + " " + text).strip()
        utterance_end = bool(getattr(result, "speech_final", False)) or text[-1:] in "।?!."

        if not utterance_end:
            await websocket.send_text(json.dumps(
                {"type": "transcript_partial", "hindi_text": state["acc_text"]},
                ensure_ascii=False))
            return

        phrase = state["acc_text"]
        state["acc_text"] = ""
        raw_pcm = bytes(state["pcm"])
        state["pcm"] = bytearray()

        emotion = (await asyncio.to_thread(classify_emotion, raw_pcm)
                   if len(raw_pcm) > 1024 else "neutral")

        log.info("Utterance: '%s' | emotion=%s", phrase[:80], emotion)
        await websocket.send_text(json.dumps({
            "type": "transcript_result", "hindi_text": phrase,
            "detected_emotion": emotion,
        }, ensure_ascii=False))

        asyncio.create_task(_translate_and_queue(
            state["prev_text"], phrase, emotion, 0.0, 0.0))
        state["prev_text"] = phrase

    dg_conn.on(LiveTranscriptionEvents.Open, on_open)
    dg_conn.on(LiveTranscriptionEvents.Transcript, on_transcript)
    dg_conn.on(LiveTranscriptionEvents.Error, on_error)

    options = LiveOptions(
        model="nova-2", language="hi", encoding="linear16",
        sample_rate=16_000, channels=1,
        interim_results=True, punctuate=True, smart_format=True,
        endpointing=300,        # ms of silence → finalize a phrase quickly
    )

    if not await dg_conn.start(options):
        log.error("Failed to start Deepgram live connection")
        await websocket.close()
        return

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("bytes"):
                state["pcm"].extend(msg["bytes"])
                await dg_conn.send(msg["bytes"])
            # JSON control frames from content.js are ignored in streaming mode
    except WebSocketDisconnect:
        log.info("Audio WS disconnected: %s", client)
    except Exception as exc:
        log.exception("Audio WS error: %s", exc)
    finally:
        try:
            await dg_conn.finish()
        except Exception:
            pass


async def _translate_and_queue(prev_text, hindi_text, emotion, ts_start, ts_end):
    try:
        payload = await run_translator(
            prev_hindi=prev_text,
            current_hindi=hindi_text,
            emotion=emotion,
            timestamp_start=ts_start,
            timestamp_end=ts_end,
        )
        await _renderer_queue.put(payload)
        log.info(
            "Queued renderer packet: %d gestures",
            len(payload.get("skeletal_sequence", [])),
        )
    except Exception as exc:
        log.error("Translator error: %s", exc)
        # FALLBACK: If Gemini API fails, send empty sequence to trigger frontend procedural ISL
        await _renderer_queue.put({
            "type": "isl_animation",
            "source_hindi": hindi_text,
            "isl_glosses": [],
            "emotion": emotion,
            "skeletal_sequence": []
        })


# ─────────────────────────────────────────────────────────────────────────────
# /ws/renderer
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/renderer")
async def ws_renderer(websocket: WebSocket):
    await websocket.accept()
    log.info("Renderer WS connected")
    try:
        while True:
            packet = await _renderer_queue.get()
            await websocket.send_text(json.dumps(packet, ensure_ascii=False))
    except WebSocketDisconnect:
        log.info("Renderer WS disconnected")
    except Exception as exc:
        log.exception("Renderer WS error: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status"              : "ok",
        "emotion_model_ready" : emotion_classifier is not None,
        "renderer_queue_depth": _renderer_queue.qsize(),
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000,
                reload=False, log_level="info")
