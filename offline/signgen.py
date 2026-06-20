"""
signgen — procedural ISL sign-clip generator
=============================================
Builds multi-frame bone-rotation clips in the EXACT format renderer.js plays
(frames = [{boneName:{x,y,z,w}}, …], absolute LOCAL quaternions), using the
real avatar rig so poses fit the model.

What this gives us WITHOUT external footage:
  • Fingerspelling (FS:NAME)  — a distinct articulated handshape per letter,
    raised to chest so the hand is readable. Real finger articulation.
  • Numbers (NUM:n)           — n extended fingers.
  • Time markers (TIME:PAST…) — directional point.
  • Content words             — a deterministic, gloss-specific motion so every
    sign looks different and intentional (honest placeholder until a real
    mocap clip from an ISL dictionary video replaces it via 04_signbank.py).

Every frame specifies arms + ALL finger joints, so nothing carries over between
signs in the renderer (which only resets bones it's told about).

Quaternion convention matches mocap_ingest.py and renderer.computePoses():
  arm locals are derived by swinging the rig's rest bone-direction onto a target
  world direction; finger curl is an absolute axis-angle about local X
  (0 = straight, ~1.5 = fully curled).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np


def norm_bone(n: str) -> str:
    """Match renderer.js normBone(): strip a mixamorig prefix + trailing _<digits>."""
    n = re.sub(r"^mixamorig:?", "", n, flags=re.I)
    return re.sub(r"_\d+$", "", n)

# Reuse the rig loader + quaternion helpers already written for mocap.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mocap_ingest as mi  # noqa: E402

FINGER_STEMS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FINGER_JOINTS = (1, 2, 3)            # bones <side>Hand<Stem>1..3 drive the curl

# ── Arm postures as explicit WRIST POSITIONS (avatar's RIGHT hand, raw rig space)
# Avatar geometry (signer.glb): right shoulder x≈-0.13, left x≈+0.13, chest y≈1.34,
# chin y≈1.45, +z = forward (toward camera). So the avatar's RIGHT hand lives at
# NEGATIVE x. We place each wrist at an exact point via inverse kinematics; the
# LEFT hand mirrors x (→ +x). Because the right hand is kept left-of-centre... no:
# right hand stays on the right (−x), left on the left (+x), with a clear gap, so
# the two hands NEVER overlap. All targets are below the chin → face stays visible.
# IK target points, SOLVED against forward-kinematics so the ACTUAL right wrist
# lands at the intended chest position with a guaranteed left-right gap (0.22-0.52
# → hands never overlap). Actual wrist y stays 0.95-1.30 (chin≈1.45) so the face
# is always clear. (Targets look extreme because this rig is scaled; what matters
# is the FK-verified actual position noted alongside.)
POSE_POS = {                # (x, y, z) IK target for the RIGHT wrist; left mirrors x
    "chest":  (-0.216, 1.112, 0.310),  # actual ≈(-0.15, 1.20, 0.32)  neutral signing space
    "raise":  (-0.192, 1.208, 0.330),  # actual ≈(-0.15, 1.30, 0.30)  a touch higher
    "low":    (-0.383, 0.526, 0.499),  # actual ≈(-0.15, 1.07, 0.31)  lower
    "out":    (-0.294, 1.141, 0.269),  # actual ≈(-0.26, 1.18, 0.28)  wider
    "fwd":    (-0.397, 0.548, 0.749),  # actual ≈(-0.12, 1.18, 0.38)  forward
    "in":     (-0.195, 1.090, 0.325),  # actual ≈(-0.11, 1.20, 0.34)  toward centre (gap kept)
    "rest":   (-0.465, 0.306, 0.196),  # actual ≈(-0.19, 0.95, 0.11)  relaxed down at side
}


class SignGen:
    def __init__(self, glb_path: str, fps: int = 12):
        self.rig = mi.Rig(glb_path)
        self.fps = fps
        # Map logical bone names (RightArm, RightHandIndex1, …) onto this rig's
        # ACTUAL node names (e.g. RightArm_039), exactly as renderer.getBone does,
        # so geometry is read from the right nodes regardless of suffixes.
        self._actual = {}
        for actual in self.rig.name_to_idx:
            self._actual.setdefault(norm_bone(actual), actual)
        # Body anchors for inverse kinematics (raw rig space).
        SR = self._pos("RightArm"); SL = self._pos("LeftArm")
        centre = (SR + SL) / 2.0
        self._shoulder = {"Right": SR, "Left": SL}
        self._armlen = {}
        self._out_axis = {}
        for side, S in self._shoulder.items():
            Lu = float(np.linalg.norm(self._pos(f"{side}ForeArm") - S))
            Lf = float(np.linalg.norm(self._pos(f"{side}Hand") - self._pos(f"{side}ForeArm")))
            self._armlen[side] = (Lu, Lf)
            self._out_axis[side] = mi.v_norm(S - centre)   # points outward from body

    def _a(self, logical: str) -> str:
        """Logical → actual rig node name (falls back to logical if absent)."""
        return self._actual.get(logical, logical)

    def _pos(self, logical: str) -> np.ndarray:
        return self.rig.rest_world_pos.get(self._a(logical), np.zeros(3))

    @staticmethod
    def _rotv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Rotate vector v by quaternion q (x,y,z,w)."""
        qv = np.array([v[0], v[1], v[2], 0.0])
        return mi.quat_mul(mi.quat_mul(q, qv), mi.quat_conj(q))[:3]

    def _rest_local(self, logical: str) -> np.ndarray:
        """Rest LOCAL rotation of a bone = conj(parent rest world) · (bone rest world)."""
        ab = self._a(logical)
        rw = self.rig.rest_world_quat.get(ab, np.array([0., 0, 0, 1.]))
        pw = self.rig.parent_world_quat(ab)
        return mi.quat_mul(mi.quat_conj(pw), rw)

    @property
    def _hand(self):
        """Per-hand cache: palm normal + per-finger flexion sign (toward palm)."""
        if not hasattr(self, "_hand_cache"):
            self._hand_cache = {}
            for side in ("Right", "Left"):
                # Palm normal = perpendicular to the hand plane (knuckle line × middle finger).
                K = mi.v_norm(self._pos(f"{side}HandPinky1") - self._pos(f"{side}HandIndex1"))
                M = mi.v_norm(self._pos(f"{side}HandMiddle4") - self._pos(f"{side}HandMiddle1"))
                N = mi.v_norm(np.cross(K, M))
                wrist = self._pos(f"{side}Hand")
                signs = {}
                for stem in FINGER_STEMS:
                    b = self._pos(f"{side}Hand{stem}1")
                    tip = self._pos(f"{side}Hand{stem}4")
                    fdir = mi.v_norm(tip - b)
                    hinge = mi.v_norm(np.cross(fdir, N))
                    wrist_dir = mi.v_norm(wrist - tip)     # fingertip should curl toward the wrist
                    best_s, best_d = 1.0, -9.0
                    for s in (1.0, -1.0):
                        cd = self._rotate_about(fdir, hinge, s * 0.7)
                        d = float(np.dot(mi.v_norm(cd), wrist_dir))
                        if d > best_d:
                            best_d, best_s = d, s
                    signs[stem] = best_s
                # Sign that makes N point OUT of the palm (the way the palm
                # faces) = the direction the fingertips move when curling.
                mb = self._pos(f"{side}HandMiddle1"); mt = self._pos(f"{side}HandMiddle4")
                fdir = mi.v_norm(mt - mb)
                hinge = mi.v_norm(np.cross(fdir, N))
                palm_motion = mi.v_norm(self._rotate_about(fdir, hinge, signs["Middle"] * 0.5) - fdir)
                palm_sign = 1.0 if float(np.dot(N, palm_motion)) > 0 else -1.0
                self._hand_cache[side] = {"N": N, "signs": signs, "palm_sign": palm_sign}
        return self._hand_cache

    # ── arm posing (replicates renderer.computePoses mk()) ────────────────────
    def _arm_local(self, bone: str, child: str, target: np.ndarray) -> np.ndarray:
        ab, ac = self._a(bone), self._a(child)
        rest_dir = self.rig.rest_dir(ab, ac)
        delta = mi.quat_from_to(rest_dir, mi.v_norm(target))
        desired = mi.quat_mul(delta, self.rig.rest_world_quat.get(ab, np.array([0., 0, 0, 1.])))
        parent_w = self.rig.parent_world_quat(ab)
        local = mi.quat_mul(mi.quat_conj(parent_w), desired)
        return local / np.linalg.norm(local)

    def _ik_dirs(self, side: str, W: np.ndarray):
        """2-bone IK: directions for (upperArm, foreArm) that place the wrist at
        world point W, with the elbow swung naturally down-and-out."""
        S = self._shoulder[side]
        Lu, Lf = self._armlen[side]
        reach = Lu + Lf
        d = W - S
        dl = float(np.linalg.norm(d))
        dl = min(max(dl, 1e-4), reach * 0.999)     # clamp into the reachable range
        n = d / np.linalg.norm(d)
        Wc = S + dl * n                            # clamped wrist target
        a = (Lu * Lu + dl * dl - Lf * Lf) / (2 * dl)   # elbow projection along n
        h = float(np.sqrt(max(0.0, Lu * Lu - a * a)))  # elbow off-axis distance
        base = S + a * n
        # Pole: elbow points down, outward (away from body) and slightly back.
        hint = self._out_axis[side] * 0.5 + np.array([0.0, -1.0, 0.0]) + np.array([0.0, 0.0, -0.4])
        perp = hint - np.dot(hint, n) * n
        if np.linalg.norm(perp) < 1e-6:
            perp = np.array([0.0, -1.0, 0.0]) - np.dot([0.0, -1.0, 0.0], n) * n
        perp = perp / np.linalg.norm(perp)
        E = base + h * perp
        return mi.v_norm(E - S), mi.v_norm(Wc - E)

    def _hand_orient(self, side: str, fore_world: np.ndarray,
                     fingers_des: np.ndarray, palm_des: np.ndarray) -> np.ndarray:
        """Local quaternion for the wrist that orients the hand so its fingers
        point along `fingers_des` and its palm faces `palm_des` (world dirs),
        regardless of the forearm's (uncontrolled) twist."""
        hd = self._hand[side]
        Hw = self.rig.rest_world_quat.get(self._a(f"{side}Hand"), np.array([0., 0, 0, 1.]))
        # Rest world frame of the hand: fingers axis, palm normal, side axis.
        f_rest = mi.v_norm(self._pos(f"{side}HandMiddle4") - self._pos(f"{side}HandMiddle1"))
        n_rest = hd["N"] * hd["palm_sign"]
        s_rest = mi.v_norm(np.cross(f_rest, n_rest)); n_rest = mi.v_norm(np.cross(s_rest, f_rest))
        # Same axes expressed in the hand's LOCAL frame (constant for the rig).
        fl = self._rotv(mi.quat_conj(Hw), f_rest)
        nl = self._rotv(mi.quat_conj(Hw), n_rest)
        sl = self._rotv(mi.quat_conj(Hw), s_rest)
        # Desired orthonormal world frame.
        f_d = mi.v_norm(fingers_des)
        n_d = mi.v_norm(palm_des - np.dot(palm_des, f_d) * f_d)
        s_d = mi.v_norm(np.cross(f_d, n_d))
        Rm = np.column_stack([f_d, n_d, s_d]) @ np.column_stack([fl, nl, sl]).T
        Hd = mi.mat3_to_quat(Rm)
        return mi.quat_mul(mi.quat_conj(fore_world), Hd)

    def arm_pose_W(self, side: str, W: np.ndarray, orient: bool = True) -> dict:
        """Pose the arm so the wrist reaches world point W (IK), optionally
        orienting the hand palm-to-viewer / fingers-up."""
        mirror = -1.0 if side == "Left" else 1.0
        up, fo = self._ik_dirs(side, np.asarray(W, dtype=float))
        out = {
            f"{side}Arm":     self._arm_local(f"{side}Arm", f"{side}ForeArm", up),
            f"{side}ForeArm": self._arm_local(f"{side}ForeArm", f"{side}Hand", fo),
        }
        if orient:
            fore_world = mi.quat_mul(
                mi.quat_from_to(self.rig.rest_dir(self._a(f"{side}ForeArm"), self._a(f"{side}Hand")), fo),
                self.rig.rest_world_quat.get(self._a(f"{side}ForeArm"), np.array([0., 0, 0, 1.])))
            fingers_des = np.array([0.10 * mirror, 0.55, 0.83])
            palm_des = np.array([0.0, 0.0, 1.0])
            out[f"{side}Hand"] = self._hand_orient(side, fore_world, fingers_des, palm_des)
        return out

    def arm_pose(self, side: str, posture: str) -> dict:
        x, y, z = POSE_POS[posture]
        if side == "Left":
            x = -x                                 # mirror to the left side
        return self.arm_pose_W(side, np.array([x, y, z], dtype=float), orient=(posture != "rest"))

    # ── finger handshape (geometric curl toward the palm) ─────────────────────
    @staticmethod
    def _rotate_about(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
        """Rodrigues rotation of vector v about unit axis by ang radians."""
        axis = mi.v_norm(axis)
        return (v * np.cos(ang)
                + np.cross(axis, v) * np.sin(ang)
                + axis * np.dot(axis, v) * (1 - np.cos(ang)))

    def _finger_local(self, side: str, stem: str, j: int, c: float) -> np.ndarray:
        """Flex joint j by c radians, as a rotation RELATIVE to the bone's rest
        pose about its true local hinge axis. Composing this way (rest_local ∘
        delta) makes the curl compound naturally down the parented finger chain
        and preserves the finger's natural rest orientation/spread."""
        hand = self._hand[side]
        ab = self._a(f"{side}Hand{stem}{j}")
        child = f"{side}Hand{stem}{j + 1}"
        fdir = mi.v_norm(self._pos(child) - self._pos(f"{side}Hand{stem}{j}"))
        hinge_world = mi.v_norm(np.cross(fdir, hand["N"]))        # flexion axis for this joint
        rw = self.rig.rest_world_quat.get(ab, np.array([0., 0, 0, 1.]))
        rest_local = mi.quat_mul(mi.quat_conj(self.rig.parent_world_quat(ab)), rw)
        hinge_local = self._rotv(mi.quat_conj(rw), hinge_world)   # hinge in the bone's local frame
        delta = mi.axis_angle_quat(hinge_local, hand["signs"][stem] * c)
        local = mi.quat_mul(rest_local, delta)
        return local / np.linalg.norm(local)

    def hand_pose(self, side: str, curls) -> dict:
        """curls = dict stem->curl (0 straight .. ~1.4 fist) or 5-tuple in stem order."""
        if not isinstance(curls, dict):
            curls = dict(zip(FINGER_STEMS, curls))
        out = {}
        for stem in FINGER_STEMS:
            c = float(np.clip(curls.get(stem, 0.0), 0, 1.5))
            for j, scale in zip(FINGER_JOINTS, (1.0, 0.9, 0.8)):
                out[f"{side}Hand{stem}{j}"] = self._finger_local(side, stem, j, c * scale)
        return out

    def _quat_dict(self, *poses) -> dict:
        merged = {}
        for p in poses:
            merged.update(p)
        return {b: {"x": round(float(q[0]), 4), "y": round(float(q[1]), 4),
                    "z": round(float(q[2]), 4), "w": round(float(q[3]), 4)}
                for b, q in merged.items()}

    def _frame(self, right_posture, right_curls, left_posture=None, left_curls=None) -> dict:
        poses = [self.arm_pose("Right", right_posture), self.hand_pose("Right", right_curls)]
        if left_posture:
            poses += [self.arm_pose("Left", left_posture), self.hand_pose("Left", left_curls or _OPEN)]
        else:
            # non-dominant hand relaxed down at the side → never overlaps the signing hand
            poses += [self.arm_pose("Left", "rest"), self.hand_pose("Left", _RELAX)]
        return self._quat_dict(*poses)

    def clip(self, frames, source) -> dict:
        dur = max(700, int(len(frames) / self.fps * 1000))
        return {"frames": frames, "duration_ms": dur, "fps": self.fps, "source": source}

    # ── high-level builders ───────────────────────────────────────────────────
    def fingerspell(self, name: str) -> dict:
        letters = [c for c in name.upper() if c.isalpha()]
        if not letters:
            return self.content("NAME")
        frames = []
        for ch in letters:
            curls = LETTER_HANDSHAPE.get(ch, _FLAT)
            # 2 frames/letter (settle + hold) → readable, ~0.33s each at 12fps
            frames.append(self._frame("chest", curls))
            frames.append(self._frame("chest", curls))
            frames.append(self._frame("chest", curls))
            frames.append(self._frame("chest", curls))
        return self.clip(frames, "fingerspell")

    def number(self, n: int) -> dict:
        n = max(0, min(10, n))
        curls = list(_FIST)
        order = ["Index", "Middle", "Ring", "Pinky", "Thumb"]
        for i in range(min(n, 5)):
            curls[FINGER_STEMS.index(order[i])] = 0.0   # extend
        frames = [self._frame("chest", curls)] * 6
        return self.clip(frames, "number")

    def directional(self, posture: str) -> dict:
        frames = [self._frame("chest", _POINT),
                  self._frame(posture, _POINT),
                  self._frame(posture, _POINT)]
        return self.clip(frames, "directional")

    def content(self, gloss: str) -> dict:
        """Deterministic, gloss-specific motion (honest placeholder).
        Eased arc with relaxed hands so it reads as smooth, intentional signing
        rather than a rigid snap between poses."""
        h = int(hashlib.md5(gloss.encode()).hexdigest(), 16)
        # Start from a calm chest base and drift to ONE nearby posture, so motion
        # is small and continuous (seamless) rather than jumping between extremes.
        neighbours = ["raise", "low", "out", "fwd", "in"]
        p_a = "chest"
        p_b = neighbours[h % len(neighbours)]
        handshapes = [_RELAX, _OPEN, _FLAT, _CUP, _POINT, _RELAX]
        hs = handshapes[(h // 13) % len(handshapes)]
        two_handed = (h // 17) % 2 == 0
        lp_a = p_a if two_handed else None
        lp_b = p_b if two_handed else None
        lhs = hs if two_handed else None

        # Ease: dwell at the start pose, glide to the second pose, settle back.
        # Repeated frames create hold/ease-in-out when sampled by progress.
        frames = [
            self._frame(p_a, _RELAX, lp_a, _RELAX if two_handed else None),
            self._frame(p_a, hs, lp_a, lhs),
            self._frame(p_a, hs, lp_a, lhs),
            self._frame(p_b, hs, lp_b, lhs),
            self._frame(p_b, hs, lp_b, lhs),
            self._frame(p_b, hs, lp_b, lhs),
            self._frame(p_a, _RELAX, lp_a, _RELAX if two_handed else None),
        ]
        return self.clip(frames, "procedural")


# ── handshape tables (curl per finger: Thumb,Index,Middle,Ring,Pinky) ─────────
# Magnitudes are radians of flexion. Kept moderate so hands read as natural,
# relaxed signing hands rather than rigid claws.
_OPEN  = (0.10, 0.05, 0.05, 0.05, 0.05)  # flat open hand, fingers together-ish
_RELAX = (0.35, 0.45, 0.45, 0.45, 0.45)  # natural relaxed hand (default)
_FLAT  = (0.45, 0.10, 0.10, 0.10, 0.10)  # fingers straight, thumb in
_FIST  = (1.00, 1.30, 1.30, 1.30, 1.30)  # closed fist
_POINT = (1.00, 0.05, 1.30, 1.30, 1.30)  # index extended
_CUP   = (0.55, 0.70, 0.70, 0.70, 0.70)  # cupped / O-ish

# Approximate, distinct handshape per letter (curl vector). Not the exact ISL
# two-handed manual alphabet, but articulate + deterministic so names read as
# a clear sequence of different handshapes. Refine freely.
LETTER_HANDSHAPE = {
    "A": _FIST, "B": _OPEN, "C": _CUP, "D": (1.0, 0.0, 1.4, 1.4, 1.4),
    "E": (1.3, 1.2, 1.2, 1.2, 1.2), "F": (0.2, 1.2, 0.0, 0.0, 0.0),
    "G": (0.4, 0.0, 1.4, 1.4, 1.4), "H": (1.2, 0.0, 0.0, 1.4, 1.4),
    "I": (1.2, 1.4, 1.4, 1.4, 0.0), "J": (1.2, 1.4, 1.4, 1.4, 0.0),
    "K": (0.6, 0.0, 0.0, 1.4, 1.4), "L": (0.0, 0.0, 1.4, 1.4, 1.4),
    "M": (1.4, 1.0, 1.0, 1.0, 1.4), "N": (1.4, 1.0, 1.0, 1.4, 1.4),
    "O": _CUP, "P": (0.8, 0.0, 0.6, 1.4, 1.4), "Q": (0.4, 0.0, 1.4, 1.4, 1.4),
    "R": (1.2, 0.3, 0.3, 1.4, 1.4), "S": _FIST, "T": (0.9, 0.9, 1.4, 1.4, 1.4),
    "U": (1.2, 0.0, 0.0, 1.4, 1.4), "V": (1.2, 0.0, 0.0, 1.4, 1.4),
    "W": (1.2, 0.0, 0.0, 0.0, 1.4), "X": (1.2, 0.7, 1.4, 1.4, 1.4),
    "Y": (0.0, 1.4, 1.4, 1.4, 0.0), "Z": (1.2, 0.0, 1.4, 1.4, 1.4),
}
