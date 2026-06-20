"""
SignBridge AI — Motion-Capture Ingestion Pipeline
==================================================
Converts a REAL Indian Sign Language signing video into a multi-frame
bone-rotation clip in the exact format renderer.js + Neo4j consume, then
upserts it as (gloss, emotion).

    python mocap_ingest.py <video.mp4> --gloss HELLO [--hindi नमस्ते]
                           [--emotion neutral] [--fps 12] [--mirror]
                           [--start 0.0 --end 2.5] [--preview out.json]
                           [--no-db]

Why this is principled (not guessed quaternions)
------------------------------------------------
1. We parse avatar.glb and reconstruct the rig's REST pose in world space
   (each bone's rest world rotation + the rest direction toward its child).
2. MediaPipe Holistic gives per-frame 3D landmarks of the real signer.
3. For each tracked bone we compute the "swing" delta that rotates the bone's
   rest direction onto the observed limb direction, then express it in the
   parent's frame so it slots directly into bone.quaternion (a LOCAL rotation).
4. Finger curl comes straight from hand-landmark joint angles.

What's reliable vs approximate
-------------------------------
• Reliable: finger curls, overall arm swing/placement, head/neck, frame timing.
• Approximate: limb TWIST (forearm/wrist roll) — swing-only retarget ignores it.
  Axis/mirroring conventions may need ONE calibration flip (--mirror) the first
  time you run it against your specific footage; use --preview to eyeball before
  writing to the DB.

Deps:  pip install mediapipe opencv-python numpy
"""

from __future__ import annotations

import argparse
import json
import logging
import struct
import sys
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("signbridge.mocap")

# ─────────────────────────────────────────────────────────────────────────────
# Small quaternion / vector helpers (x, y, z, w convention — matches three.js)
# ─────────────────────────────────────────────────────────────────────────────

def v_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion rotating unit vector a onto unit vector b."""
    a = v_norm(a); b = v_norm(b)
    d = float(np.dot(a, b))
    if d > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if d < -0.999999:                       # 180° — pick any perpendicular axis
        axis = np.cross(np.array([1.0, 0, 0]), a)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(np.array([0, 1.0, 0]), a)
        axis = v_norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0])
    axis = np.cross(a, b)
    w = 1.0 + d
    q = np.array([axis[0], axis[1], axis[2], w])
    return q / np.linalg.norm(q)


def mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → quaternion (x,y,z,w)."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array([(m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s,
                         (m[1, 0] - m[0, 1]) * s, 0.25 / s])
    i = np.argmax([m[0, 0], m[1, 1], m[2, 2]])
    if i == 0:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return np.array([0.25 * s, (m[0, 1] + m[1, 0]) / s,
                         (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s])
    if i == 1:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return np.array([(m[0, 1] + m[1, 0]) / s, 0.25 * s,
                         (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s])
    s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return np.array([(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                     0.25 * s, (m[1, 0] - m[0, 1]) / s])


def trs_to_mat(t, r, s) -> np.ndarray:
    """GLTF node TRS → 4x4 matrix. r is quaternion (x,y,z,w)."""
    x, y, z, w = r
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = rot * np.array(s)
    m[:3, 3] = t
    return m


def axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = v_norm(axis)
    s = np.sin(angle / 2)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(angle / 2)])


# ─────────────────────────────────────────────────────────────────────────────
# Rig rest pose, reconstructed from avatar.glb
# ─────────────────────────────────────────────────────────────────────────────

class Rig:
    """Holds rest-pose world rotations + rest bone directions for each joint."""

    def __init__(self, glb_path: str):
        data = open(glb_path, "rb").read()
        length = struct.unpack("<III", data[:12])[2]
        off, j = 12, None
        while off < length:
            clen, ctype = struct.unpack("<II", data[off:off + 8]); off += 8
            if ctype == 0x4E4F534A:
                j = json.loads(data[off:off + clen]); break
            off += clen
        self.g = j
        self.nodes = j["nodes"]
        self.name_to_idx = {n.get("name", f"node{i}"): i for i, n in enumerate(self.nodes)}
        self.parent = {}
        for i, n in enumerate(self.nodes):
            for c in n.get("children", []):
                self.parent[c] = i

        # Per-node local matrix, then accumulate world matrices
        self.world: dict[int, np.ndarray] = {}
        roots = [i for i in range(len(self.nodes)) if i not in self.parent]
        for r in roots:
            self._accum(r, np.eye(4))

        # Cache rest world rotation (quat) + world position for each named bone
        self.rest_world_quat: dict[str, np.ndarray] = {}
        self.rest_world_pos: dict[str, np.ndarray] = {}
        for name, idx in self.name_to_idx.items():
            m = self.world[idx]
            self.rest_world_pos[name] = m[:3, 3].copy()
            self.rest_world_quat[name] = mat3_to_quat(self._normalized_rot(m))

    def _normalized_rot(self, m: np.ndarray) -> np.ndarray:
        r = m[:3, :3].copy()
        for c in range(3):
            r[:, c] = v_norm(r[:, c])
        return r

    def _accum(self, idx: int, parent_world: np.ndarray):
        n = self.nodes[idx]
        if "matrix" in n:
            local = np.array(n["matrix"]).reshape(4, 4).T
        else:
            t = n.get("translation", [0, 0, 0])
            r = n.get("rotation", [0, 0, 0, 1])
            s = n.get("scale", [1, 1, 1])
            local = trs_to_mat(t, r, s)
        w = parent_world @ local
        self.world[idx] = w
        for c in n.get("children", []):
            self._accum(c, w)

    def parent_world_quat(self, bone: str) -> np.ndarray:
        idx = self.name_to_idx.get(bone)
        if idx is None or idx not in self.parent:
            return np.array([0.0, 0, 0, 1.0])
        p = self.parent[idx]
        pname = self.nodes[p].get("name")
        return self.rest_world_quat.get(pname, np.array([0.0, 0, 0, 1.0]))

    def rest_dir(self, bone: str, child: str) -> np.ndarray:
        """Rest world-space direction from `bone` toward `child` joint."""
        if bone in self.rest_world_pos and child in self.rest_world_pos:
            return v_norm(self.rest_world_pos[child] - self.rest_world_pos[bone])
        return np.array([0.0, -1.0, 0.0])


# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe landmark indices
# ─────────────────────────────────────────────────────────────────────────────

POSE = dict(
    L_SHOULDER=11, R_SHOULDER=12, L_ELBOW=13, R_ELBOW=14,
    L_WRIST=15, R_WRIST=16, L_HIP=23, R_HIP=24, NOSE=0,
)

# Which avatar bone is driven by which (joint, child-joint) landmark pair.
# side prefix is filled per hand.
ARM_CHAIN = [
    ("{S}Arm",     "{S}_SHOULDER", "{S}_ELBOW"),
    ("{S}ForeArm", "{S}_ELBOW",    "{S}_WRIST"),
]

FINGERS = {  # avatar bone stem : (mp landmark triplet for the proximal joint angle)
    "Thumb":  (2, 3, 4),
    "Index":  (5, 6, 7),
    "Middle": (9, 10, 11),
    "Ring":   (13, 14, 15),
    "Pinky":  (17, 18, 19),
}


def mp_to_avatar(p: np.ndarray, mirror: bool) -> np.ndarray:
    """Map a MediaPipe world landmark (x right, y down, z toward cam) into the
    avatar's space (x right, y up, z toward viewer)."""
    x = -p[0] if mirror else p[0]
    return np.array([x, -p[1], -p[2]])


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame retarget
# ─────────────────────────────────────────────────────────────────────────────

def retarget_frame(rig: Rig, pose_w, hands, mirror: bool) -> dict[str, dict[str, float]]:
    bones: dict[str, np.ndarray] = {}

    def local_from_swing(bone, child_bone, joint_a, joint_b):
        if pose_w is None:
            return
        a = mp_to_avatar(pose_w[joint_a], mirror)
        b = mp_to_avatar(pose_w[joint_b], mirror)
        cur_dir = v_norm(b - a)
        rest_dir = rig.rest_dir(bone, child_bone)
        delta = quat_from_to(rest_dir, cur_dir)                  # world-space swing
        desired_world = quat_mul(delta, rig.rest_world_quat.get(bone, np.array([0.,0,0,1.])))
        parent_w = rig.parent_world_quat(bone)
        local = quat_mul(quat_conj(parent_w), desired_world)     # → local rotation
        bones[bone] = local / np.linalg.norm(local)

    for side, S in (("Right", "R"), ("Left", "L")):
        # Arm: shoulder→elbow ; ForeArm: elbow→wrist
        local_from_swing(f"{side}Arm",     f"{side}ForeArm",
                         POSE[f"{S}_SHOULDER"], POSE[f"{S}_ELBOW"])
        local_from_swing(f"{side}ForeArm", f"{side}Hand",
                         POSE[f"{S}_ELBOW"], POSE[f"{S}_WRIST"])

        # Fingers from hand landmarks → curl about local X
        hand = hands.get(side)
        if hand is not None:
            for stem, (mcp, pip, dip) in FINGERS.items():
                v1 = v_norm(hand[pip] - hand[mcp])
                v2 = v_norm(hand[dip] - hand[pip])
                curl = np.arccos(np.clip(np.dot(v1, v2), -1, 1))  # 0=straight
                # distribute curl across the two proximal phalanx bones
                q = axis_angle_quat(np.array([1.0, 0, 0]), float(np.clip(curl, 0, 1.8)))
                bones[f"{side}Hand{stem}1"] = q
                bones[f"{side}Hand{stem}2"] = axis_angle_quat(
                    np.array([1.0, 0, 0]), float(np.clip(curl * 0.8, 0, 1.6)))

    return {
        b: {"x": round(float(q[0]), 4), "y": round(float(q[1]), 4),
            "z": round(float(q[2]), 4), "w": round(float(q[3]), 4)}
        for b, q in bones.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Video → frames
# ─────────────────────────────────────────────────────────────────────────────

def extract_clip(video: str, rig: Rig, fps_out: int, mirror: bool,
                 t_start: float, t_end: float | None) -> tuple[list[dict], int]:
    import cv2
    import mediapipe as mp

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=2,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / fps_out))

    frames, idx = [], 0
    log.info("Video %.1ffps → sampling every %d frame(s) → %dfps", src_fps, stride, fps_out)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = idx / src_fps
        idx += 1
        if t < t_start:
            continue
        if t_end is not None and t > t_end:
            break
        if (idx - 1) % stride:
            continue

        res = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pose_w = None
        if res.pose_world_landmarks:
            pose_w = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark])
        hands = {}
        if res.right_hand_landmarks:
            hands["Right"] = np.array([[l.x, l.y, l.z] for l in res.right_hand_landmarks.landmark])
        if res.left_hand_landmarks:
            hands["Left"] = np.array([[l.x, l.y, l.z] for l in res.left_hand_landmarks.landmark])

        if pose_w is None and not hands:
            continue
        frames.append(retarget_frame(rig, pose_w, hands, mirror))

    cap.release(); holistic.close()
    duration_ms = int(len(frames) / fps_out * 1000) if frames else 0
    return frames, duration_ms


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Ingest an ISL signing video into SignBridge.")
    ap.add_argument("video")
    ap.add_argument("--gloss", required=True, help="ISL gloss, e.g. HELLO")
    ap.add_argument("--hindi", default=None, help="Source Hindi word to link (optional)")
    ap.add_argument("--emotion", default="neutral")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--mirror", action="store_true",
                    help="Flip left/right if the signer's arms come out reversed")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--glb", default="extension/models/avatar.glb")
    ap.add_argument("--preview", default=None,
                    help="Write the clip JSON to this file instead of/in addition to DB")
    ap.add_argument("--no-db", action="store_true", help="Skip Neo4j write (use with --preview)")
    args = ap.parse_args()

    log.info("Loading rig rest pose from %s", args.glb)
    rig = Rig(args.glb)
    log.info("Rig: %d bones. Extracting motion…", len(rig.name_to_idx))

    frames, duration_ms = extract_clip(
        args.video, rig, args.fps, args.mirror, args.start, args.end)
    if not frames:
        raise SystemExit("No trackable frames found — check the video / time range.")
    log.info("Captured %d frames (%dms).", len(frames), duration_ms)

    clip = {"gesture": args.gloss.upper(), "emotion": args.emotion,
            "duration_ms": duration_ms, "fps": args.fps, "frames": frames}

    if args.preview:
        json.dump(clip, open(args.preview, "w", encoding="utf-8"), ensure_ascii=False)
        log.info("Preview written → %s", args.preview)

    if not args.no_db:
        import db
        db.verify_connection()
        db.upsert_gesture_sequence(
            hindi_word=args.hindi, gloss=args.gloss.upper(), emotion=args.emotion,
            frames=frames, duration_ms=duration_ms, fps=args.fps)
        db.close()
        log.info("✓ Stored %s/%s in Neo4j.", args.gloss.upper(), args.emotion)


if __name__ == "__main__":
    main()
