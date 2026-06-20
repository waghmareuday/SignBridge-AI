# SignBridge AI — Curated Overlay Pipeline

Turns **one** real Hindi video into a perfectly timed ISL avatar performance that
the Chrome extension overlays on the YouTube page, in sync with playback.

This is the honest, demo-grade path: the **full pipeline is real** (subtitles →
ISL gloss → emotion → per-sign animation → time-aligned overlay); the only thing
that's curated rather than live is that we process one video offline so every
sign is correct and there's zero latency.

## The demo video
`GqsaSD_0MKc` — *टीवी की सच्चाई* ("The Truth About TV"), a 4:02 children's moral
story. Slow, concrete vocabulary; has a real Hindi caption track + an English
reference track (bilingual ground truth, no ASR guesswork).

## Pipeline (offline, run once)
```
.venv\Scripts\python.exe offline\run_all.py
```
| Stage | File | Output |
|------|------|--------|
| 01 | `01_fetch.py` | yt-dlp pulls subtitle tracks (`data/*.json3`) |
| 02 | `02_segment.py` | sentence-level timed Hindi + English ref → `build/transcript.json` |
| 03 | `03_gloss.py` | Gemini → ISL gloss + emotion per segment → `build/gloss_timeline.json` *(hand-editable)* |
| 04 | `04_signbank.py` | each unique gloss → animation clip → `build/signbank.json` |
| 05 | `05_build_timeline.py` | merge + time-align → **`extension/timeline.json`** |

## Run the demo
1. `chrome://extensions` → Developer mode → **Load unpacked** → select `extension/`.
2. Open `https://www.youtube.com/watch?v=GqsaSD_0MKc`.
3. The ISL avatar overlay auto-opens (or click **🎬 Show ISL Avatar**). Play the
   video — the avatar signs, mouths, and emotes in sync. Drag/resize the overlay.

## How signs are produced (quality ladder)
Each gloss is resolved in priority order in `04_signbank.py`:
1. **Real mocap** — if `offline/sign_sources.json` maps the gloss to an ISL
   dictionary clip, `mocap_ingest.py` retargets it (real ISL hands).
2. **Fingerspelling** — `FS:NAME` → per-letter handshapes (real finger articulation).
3. **Number** — `NUM:n` → n extended fingers.
4. **Time marker** — `TIME:PAST/…` → directional point.
5. **Procedural** — deterministic, gloss-specific placeholder motion.

Today ~96% of content words are procedural placeholders. **To raise realism**,
add real ISL clips and rerun — placeholders get replaced one sign at a time:
```jsonc
// offline/sign_sources.json
{
  "STUDY": { "file": "offline/clips/study.mp4", "start": 0.0, "end": 2.2, "mirror": false },
  "WATCH": { "file": "offline/clips/watch.mp4" }
}
```
Then `python offline\04_signbank.py && python offline\05_build_timeline.py`.

## Fixing a wrong translation
Edit the `gloss` arrays in `build/gloss_timeline.json` by hand, then rerun
stages 04+05 (or `run_all.py` — it preserves your edits unless `--regloss`).

## Interview framing (honest)
> Full real-time *open-domain* Hindi→ISL is unsolved — no Hindi↔ISL parallel
> corpus, no complete sign-mocap dataset. I built the **complete end-to-end
> pipeline** (subtitles → ISL gloss with ISL grammar → emotion → per-sign
> animation → time-synced overlay) and demonstrated it on a curated video. The
> avatar fingerspells names, signs numbers, mouths the words and emotes. The
> remaining gap is purely **data**: a parallel corpus and a mocap sign library —
> which the `sign_sources.json` + `mocap_ingest.py` path fills incrementally.
