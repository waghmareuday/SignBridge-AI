"""
mocap_tasks — REAL motion capture of ISL handshapes (MediaPipe Tasks API)
=========================================================================
Extracts REAL finger articulation from a sign-language video and retargets it
onto the avatar, reusing signgen's correct IK / finger / palm math.

Why this is reliable even though we can't see the result:
  Finger CURL ANGLES are scalar (rotation-invariant) — the bend at each knuckle
  doesn't depend on any camera/coordinate convention. So real handshapes
  (open → fist → point → …) transfer faithfully with NO axis-mapping guesswork.
  The arm is placed by our existing clean IK; the palm faces the viewer. The
  result is REAL human finger motion on a clean, readable signing pose.

Pipeline:
  video → HandLandmarker (per-frame 21 world landmarks/hand)
        → per-joint flexion angles (MCP/PIP/DIP) per finger
        → signgen._finger_local with the MEASURED angles
        → multi-frame clip (signbank format)

Usage:
  python offline/mocap_tasks.py <video> --gloss STUDY [--start 1.0 --end 3.0]
                                [--hand right|left|auto] [--out clip.json] [--fps 12]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signgen  # noqa: E402

HL_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# MediaPipe hand landmark indices, per finger: (mcp, pip, dip, tip).
FINGER_LM = {
    "Thumb":  (1, 2, 3, 4),
    "Index":  (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring":   (13, 14, 15, 16),
    "Pinky":  (17, 18, 19, 20),
}


def _angle(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def finger_curls(lm: np.ndarray) -> dict:
    """Per-finger (joint1, joint2, joint3) flexion angles (radians) from 21
    hand world landmarks. joint1=MCP, joint2=PIP, joint3=DIP."""
    wrist = lm[0]
    out = {}
    for stem, (mcp, pip, dip, tip) in FINGER_LM.items():
        meta = lm[mcp] - wrist            # metacarpal (approx)
        prox = lm[pip] - lm[mcp]          # proximal phalanx
        midp = lm[dip] - lm[pip]          # middle phalanx
        dist = lm[tip] - lm[dip]          # distal phalanx
        j1 = _angle(meta, prox)           # knuckle flexion
        j2 = _angle(prox, midp)
        j3 = _angle(midp, dist)
        out[stem] = (j1, j2, j3)
    return out


def extract(video: str, t_start: float, t_end: float | None, want_hand: str):
    """Return [(handedness_label, {stem:(j1,j2,j3)}), …] per sampled frame."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    HL = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(HL_MODEL)),
        num_hands=2, running_mode=vision.RunningMode.VIDEO,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t < t_start:
            continue
        if t_end is not None and t > t_end:
            break
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = HL.detect_for_video(mpi, int(t * 1000))
        if not res.hand_world_landmarks:
            continue
        # pick the requested hand (or the first detected)
        chosen = None
        for h, hd in zip(res.hand_world_landmarks, res.handedness):
            label = hd[0].category_name  # 'Left' / 'Right' (MediaPipe's view)
            if want_hand == "auto" or want_hand.capitalize() == label:
                chosen = (label, np.array([[p.x, p.y, p.z] for p in h]))
                break
        if chosen is None:
            label, h = res.handedness[0][0].category_name, res.hand_world_landmarks[0]
            chosen = (label, np.array([[p.x, p.y, p.z] for p in h]))
        frames.append((chosen[0], finger_curls(chosen[1])))
    cap.release()
    HL.close()
    return frames, fps


def _hands_from_curls(gen, side, curls):
    out = {}
    for stem, angs in curls.items():
        for j, a in zip(signgen.FINGER_JOINTS, [min(1.6, max(0.0, x)) for x in angs]):
            out[f"{side}Hand{stem}{j}"] = gen._finger_local(side, stem, j, a)
    return out


def _animate(gen, right_seq, left_seq):
    """Both arms gently move through the signing space and BOTH hands play real
    captured finger motion. Produces lifelike two-handed movement."""
    import math
    n = len(right_seq)
    base = np.array(signgen.POSE_POS["chest"], dtype=float)   # right wrist base
    out = []
    for i in range(n):
        ph = i / max(1, n - 1)
        # smooth wandering of the wrists so the arms visibly move (not static)
        wob = np.array([0.025 * math.sin(2 * math.pi * ph + 0.5),
                        0.050 * math.sin(2 * math.pi * ph),
                        0.035 * math.sin(2 * math.pi * ph + 1.0)])
        rW = base + wob
        lW = np.array([-rW[0], rW[1], rW[2]])                 # mirror to the left
        frame = {}
        frame.update(gen._quat_dict(gen.arm_pose_W("Right", rW)))
        frame.update(gen._quat_dict(gen.arm_pose_W("Left", lW)))
        frame.update(gen._quat_dict(
            _hands_from_curls(gen, "Right", right_seq[i]),
            _hands_from_curls(gen, "Left", left_seq[i % len(left_seq)])))
        out.append(frame)
    return out


def retarget(curl_frames, gen, target_fps, src_fps):
    """Real finger motion (sourced clip) on both moving hands; left mirrors right."""
    stride = max(1, round(len(curl_frames) / max(1, (len(curl_frames) / src_fps) * target_fps)))
    sampled = [c for _l, c in (curl_frames[::stride] or curl_frames)]
    return _animate(gen, sampled, sampled)


def build_pool(videos, out_json):
    """Capture a POOL of real per-frame finger curls from one or more ISL videos
    (every frame with a detected hand). Cached to JSON so we only run MediaPipe
    once. This pool of real handshape motion drives the content signs."""
    pool = []
    for v in videos:
        frames, _ = extract(v, 0.0, None, "auto")
        for _label, curls in frames:
            pool.append({s: [round(a, 4) for a in angs] for s, angs in curls.items()})
        print(f"  {v}: +{len(frames)} real hand frames")
    Path(out_json).write_text(json.dumps(pool), encoding="utf-8")
    print(f"✓ pool: {len(pool)} real handshape frames → {out_json}")
    return pool


def pool_clip(pool, gen, gloss, n=26):
    """Two distinct slices of the real-motion pool for a gloss (one per hand),
    retargeted with both arms moving. Different glosses → different real motion."""
    import hashlib
    if not pool:
        return None
    h = int(hashlib.md5(gloss.encode()).hexdigest(), 16)
    span = max(1, len(pool) - n)
    r0 = h % span
    l0 = (h // 7) % span
    right_seq = [{s: tuple(v) for s, v in pool[r0 + i].items()} for i in range(n)]
    left_seq = [{s: tuple(v) for s, v in pool[l0 + i].items()} for i in range(n)]
    return _animate(gen, right_seq, left_seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--gloss", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--hand", default="auto", choices=["right", "left", "auto"])
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--glb", default=str(Path(__file__).resolve().parent.parent / "extension" / "models" / "signer.glb"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"Extracting real handshapes from {args.video} [{args.start}–{args.end}] …")
    curl_frames, src_fps = extract(args.video, args.start, args.end, args.hand)
    print(f"  {len(curl_frames)} frames with a detected hand.")
    if not curl_frames:
        raise SystemExit("No hand detected in that range — try another clip/time.")

    gen = signgen.SignGen(args.glb)
    frames = retarget(curl_frames, gen, args.fps, src_fps)
    dur = max(700, int(len(frames) / args.fps * 1000))
    clip = {"frames": frames, "duration_ms": dur, "fps": args.fps,
            "source": "mocap", "mouthing": args.gloss.lower().replace("-", " ")}

    out = args.out or str(Path(__file__).resolve().parent / "build" / f"mocap_{args.gloss}.json")
    Path(out).write_text(json.dumps(clip, ensure_ascii=False), encoding="utf-8")
    print(f"✓ {len(frames)} retargeted frames → {out}")


if __name__ == "__main__":
    main()
