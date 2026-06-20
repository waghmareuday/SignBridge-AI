/**
 * renderer.js — SignBridge AI Avatar Renderer
 * =============================================
 * Connects to ws://localhost:8000/ws/renderer for ISL animation packets.
 * Loads a full-body Mixamo-rigged GLB avatar.
 * Drives all hand + arm bones via Quaternion.slerp at 60 fps.
 * Maps detected_emotion → avatar facial morph targets.
 * Maintains a look-ahead animation queue so 60-second packets never freeze.
 */

import * as THREE    from './vendor/three.module.min.js';
import { GLTFLoader } from './vendor/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from './vendor/addons/libs/meshopt_decoder.module.js';

// ─────────────────────────────────────────────────────────────────────────────
// CONFIG
// ─────────────────────────────────────────────────────────────────────────────

const WS_RENDERER_URL   = 'ws://localhost:8000/ws/renderer';
// signer.glb = a realistic Ready Player Me female avatar with a full Mixamo
// hand rig (fingers) AND Oculus visemes + ARKit expression blendshapes — so it
// signs, lip-syncs AND emotes. (woman.glb has NO morphs → no face animation;
// avatar.glb works too but is the stock CC head.)
const MODEL_PATH        = 'models/signer.glb';
const SLERP_BONE        = 0.08;   // bone interpolation speed per frame
const SLERP_MORPH       = 0.14;   // morph target interpolation speed (higher = emotion/lip-sync register faster)
const RECONNECT_DELAY   = 3000;   // ms between WS reconnect attempts

// PLAYBACK (overlay) MODE — when the page is opened with ?overlay=1 the avatar
// is driven by a pre-built animation_timeline.json synced to the YouTube
// video's currentTime (pushed in via postMessage), instead of the live backend.
// This is the curated, latency-free demo path.
const PLAYBACK_MODE = (typeof location !== 'undefined') &&
                      new URLSearchParams(location.search).has('overlay');
const TIMELINE_URL  = (typeof chrome !== 'undefined' && chrome.runtime)
                      ? chrome.runtime.getURL('timeline.json') : 'timeline.json';

// ─────────────────────────────────────────────────────────────────────────────
// MORPH TARGETS — mapped to the avatar's ACTUAL names (Reallusion CC/iClone head)
// ─────────────────────────────────────────────────────────────────────────────
// The model's morphTargetDictionary keys look like "h_expressions.RbrowUp_h"
// (head mesh) and "t_AE_AA_h" / "OutMiddle_tg_h" (teeth). We match by the bare
// "core" name (after the last '.', minus a leading "t_" and trailing "_h"/"_tg")
// so a single logical name drives both head and teeth meshes.

// Phoneme viseme → candidate morph names. First the Reallusion CC head's names,
// then the Oculus/Ready-Player-Me viseme names, so the SAME code drives either
// model — only the morphs that actually exist on the loaded GLB get applied.
const VISEME_MORPH = {
  AA:  ['AE_AA',  'viseme_aa'],
  E:   ['Ax_E',   'viseme_E'],
  I:   ['TD_I',   'viseme_I'],
  O:   ['AO_a',   'viseme_O'],
  OO:  ['UH_OO',  'viseme_U'],
  U:   ['UW_U',   'viseme_U'],
  FV:  ['FV',     'viseme_FF'],
  S:   ['S',      'viseme_SS'],
  SH:  ['SH_CH',  'viseme_CH'],
  MPB: ['MPB_Up', 'viseme_PP'],
  KG:  ['KG',     'viseme_kk'],
  EST: ['H_EST',  'viseme_E'],
};

// Latin letter → viseme key. Coarse, but produces natural open/round/closed
// mouth shapes that track the rhythm of the word being mouthed.
const LETTER_VISEME = {
  a:'AA', e:'E', i:'I', o:'O', u:'U', y:'I',
  m:'MPB', b:'MPB', p:'MPB',
  f:'FV',  v:'FV',
  s:'S',   z:'S',   c:'S',  x:'S',
  j:'SH',  q:'KG',  k:'KG', g:'KG',
  t:'E',   d:'E',   n:'E',  l:'E',  r:'E',  w:'U',  h:'EST',
};

// Logical expression channel → candidate model morphs (CC names + ARKit/RPM
// names). Only those present on the loaded GLB are applied.
const EXPRESSION_PARTS = {
  browUp:    ['RbrowUp', 'LbrowUp', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight'],
  browDown:  ['RbrowDown', 'LbrowDown', 'browDownLeft', 'browDownRight'],
  smileOpen: ['RsmileOpen', 'LsmileOpen', 'mouthSmileLeft', 'mouthSmileRight'],
  smileClose:['RsmileClose', 'LsmileClose'],
  mouthSad:  ['RmouthSad', 'LmouthSad', 'mouthFrownLeft', 'mouthFrownRight'],
  sad:       ['Rsad', 'Lsad'],
  disgust:   ['Rdisgust', 'Ldisgust', 'noseSneerLeft', 'noseSneerRight'],
  squint:    ['Rsquint', 'Lsquint', 'eyeSquintLeft', 'eyeSquintRight'],
  eyeOpen:   ['ReyeOpen', 'LeyeOpen', 'eyeWideLeft', 'eyeWideRight'],
  lowLid:    ['RlowLid', 'LlowLid'],
  MouthOpen: ['MouthOpen', 'jawOpen'],
  JawCompress:['JawCompress', 'mouthClose'],
};

// Emotion → expression channel influences (0..1). Tuned strong + distinct so
// the feeling reads clearly at a glance (squint = genuine cheek-raised smile).
const EMOTION_EXPRESSION = {
  neutral:     { browUp: 0.05 },
  questioning: { browUp: 0.85, eyeOpen: 0.45, MouthOpen: 0.15 },
  excited:     { smileOpen: 1.0,  browUp: 0.75, eyeOpen: 0.65, squint: 0.35, MouthOpen: 0.25 },
  happy:       { smileOpen: 0.95, smileClose: 0.25, squint: 0.4, browUp: 0.25 },
  sad:         { mouthSad: 0.9,  sad: 0.6, browUp: 0.35, lowLid: 0.45 },
  angry:       { browDown: 1.0,  squint: 0.75, disgust: 0.45, JawCompress: 0.3 },
  surprised:   { browUp: 1.0,  eyeOpen: 1.0,  MouthOpen: 0.7 },
  fearful:     { browUp: 0.85, eyeOpen: 0.85, mouthSad: 0.45, lowLid: 0.2 },
};

// Eyelid-close channels used by the blink driver (CC + ARKit/RPM names).
const BLINK_PARTS = ['ReyeClose', 'LeyeClose', 'eyeBlinkLeft', 'eyeBlinkRight'];

// Natural poses, COMPUTED at load from each model's own rest geometry
// (works for any rig). IDLE = arms relaxed at sides; SIGN = hands at chest.
let IDLE_POSE = {};
let SIGN_POSE = {};

// Every morph suffix we actively manage — lerped toward target (0 if unset) each frame.
const MANAGED_MORPHS = Array.from(new Set([
  ...Object.values(VISEME_MORPH).flat(),
  ...Object.values(EXPRESSION_PARTS).flat(),
  ...BLINK_PARTS,
]));

// ─────────────────────────────────────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────────────────────────────────────

// Three.js
let scene, camera, renderer, clock, mixer;
let avatar        = null;
let boneMap       = {};          // exact boneName → THREE.Bone
let boneNorm      = {};          // normalized name (suffix/prefix stripped) → THREE.Bone
let facesMeshes   = [];          // SkinnedMesh[] that have morph targets
let restQuats     = {};          // boneName → rest THREE.Quaternion (clone)
let idleAction    = null;

// WebSocket
let ws            = null;

// Animation queue — items pushed from WS, consumed by render loop
// Each item is a full isl_animation packet from the backend
const animQueue   = [];          // [{timestamp_start, timestamp_end, skeletal_sequence, emotion}]
let activeGesture = null;        // current SkeletalSequence entry being played
let gestureStart  = 0;           // performance.now() when it started
let currentEmotion = 'neutral';

// Target values (lerped toward per frame)
let targetBoneQuats = {};        // boneName → THREE.Quaternion
let targetMorphs    = {};        // morph suffix → float (rebuilt each frame)

// Morph resolution cache: suffix → [{ influences:Float32Array, idx:int }, ...]
let morphIndex      = {};
let morphResolved   = false;

// Lip-sync viseme timeline for the active gesture
let visemeTimeline  = [];        // [{ v:'AA', start:ms, end:ms }]

// Micro-animations state
let lastBlinkTime = 0;
let nextBlinkDelay = 3000;

// Stats
let frameCount = 0, lastFpsTime = performance.now();

// ─────────────────────────────────────────────────────────────────────────────
// DOM
// ─────────────────────────────────────────────────────────────────────────────

const $ = id => document.getElementById(id);
const canvasEl       = $('three-canvas');
const canvasWrap     = $('canvas-wrap');
const connStatus     = $('conn-status');
const connLabel      = $('conn-label');
const glossRibbon    = $('gloss-ribbon');
const emotionBadge   = $('emotion-badge');
const transcriptEl   = $('transcript-text');
const placeholder    = $('model-placeholder');
const statGestures   = $('stat-gestures');
const statFps        = $('stat-fps');
const statQueue      = $('stat-queue');

// ─────────────────────────────────────────────────────────────────────────────
// THREE.JS SCENE
// ─────────────────────────────────────────────────────────────────────────────

function initScene() {
  clock = new THREE.Clock();

  renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
  renderer.toneMapping       = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.setClearColor(0x000000, 0);

  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x06060f, 0.10);

  // Camera — framed to upper body (≈ thighs → top of head) so the signing
  // space (hands at chest) and facial expressions fill the panel.
  // Avatar is auto-normalized to 2m tall standing on y=0, so head-top ≈ 2.0.
  // Frame the upper body: full face near the top, chest + hands in view.
  // Tweak z (smaller = tighter) and lookAt.y (higher = aim more at the face).
  camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
  camera.position.set(0, 1.60, 1.62);
  camera.lookAt(0, 1.54, 0);

  // Lighting rig — neutral studio 3-point so skin reads as natural, not sci-fi.
  // Soft sky/ground ambient
  scene.add(new THREE.HemisphereLight(0xffffff, 0x4a4a55, 0.75));

  // Key light — warm, soft, front-upper-right, casts shadow
  const key = new THREE.DirectionalLight(0xfff2e6, 1.45);
  key.position.set(1.5, 3.5, 2.8);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0005;
  scene.add(key);

  // Fill light — soft, neutral, front-left, opens up the shadow side
  const fill = new THREE.DirectionalLight(0xeaf0ff, 0.55);
  fill.position.set(-2.5, 1.2, 2.0);
  scene.add(fill);

  // Rim/back light — subtle, separates her from the dark background
  const rim = new THREE.DirectionalLight(0xffffff, 0.6);
  rim.position.set(-1.0, 2.5, -2.5);
  scene.add(rim);

  // Floor — neutral matte with a soft contact shadow
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x15151c, roughness: 0.95, metalness: 0.0 });
  const floor = new THREE.Mesh(new THREE.CircleGeometry(1.8, 64), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  resizeRenderer();
  window.addEventListener('resize', resizeRenderer);
  renderer.setAnimationLoop(renderLoop);
}

function resizeRenderer() {
  const w = canvasWrap.clientWidth, h = canvasWrap.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

// ─────────────────────────────────────────────────────────────────────────────
// AVATAR LOADING
// ─────────────────────────────────────────────────────────────────────────────

let currentAvatarSrc = MODEL_PATH;

/** Remove the current avatar and reset all per-model state, so a new GLB can
 *  be loaded cleanly at runtime (avatar personalization). */
function disposeAvatar() {
  if (!avatar) return;
  scene.remove(avatar);
  avatar.traverse(o => {
    if (o.isMesh) {
      o.geometry?.dispose?.();
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach(m => m?.dispose?.());
    }
  });
  avatar = null; boneMap = {}; boneNorm = {}; facesMeshes = []; restQuats = {};
  targetBoneQuats = {}; targetMorphs = {}; morphIndex = {}; morphResolved = false;
  IDLE_POSE = {}; SIGN_POSE = {};
  animQueue.length = 0; activeGesture = null; visemeTimeline = [];
}

function loadAvatar(src = currentAvatarSrc) {
  currentAvatarSrc = src;
  disposeAvatar();
  if (placeholder) {
    placeholder.style.display = '';
    placeholder.querySelector('p').textContent = 'Loading avatar…';
  }
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  loader.load(
    src,

    (gltf) => {
      avatar = gltf.scene;
      avatar.traverse(obj => {
        if (obj.isMesh) {
          obj.castShadow = obj.receiveShadow = true;
          // Collect face meshes (those with morph targets)
          if (obj.morphTargetDictionary && Object.keys(obj.morphTargetDictionary).length) {
            facesMeshes.push(obj);
          }
        }
        if (obj.isBone) {
          boneMap[obj.name] = obj;
          const norm = normBone(obj.name);          // "RightArm_039" → "RightArm"
          if (!(norm in boneNorm)) boneNorm[norm] = obj;
        }
      });

      // Auto-scale to fit 2 m height
      const box = new THREE.Box3().setFromObject(avatar);
      const h   = box.max.y - box.min.y || 1;
      avatar.scale.setScalar(2.0 / h);
      box.setFromObject(avatar);
      avatar.position.y -= box.min.y;

      scene.add(avatar);
      if (placeholder) placeholder.style.display = 'none';

      // Save rest quaternions
      for (const [name, bone] of Object.entries(boneMap)) {
        restQuats[name] = bone.quaternion.clone();
      }

      // Compute natural idle + signing poses from THIS rig's own rest geometry
      computePoses();

      // We drive the skeleton manually — do NOT play any bundled clip, it would
      // fight our bone control and cause jitter.
      mixer = null;

      const faceNote = facesMeshes.length ? '' : '  ⚠ no face morphs → lip-sync/emotion disabled for this model';
      console.log(`[Renderer] Avatar loaded: ${src}. Bones: ${Object.keys(boneMap).length}, Face meshes: ${facesMeshes.length}.${faceNote}`);
    },

    (xhr) => {
      const pct = Math.round((xhr.loaded / (xhr.total || 1)) * 100);
      if (placeholder) placeholder.querySelector('p').textContent = `Loading avatar… ${pct}%`;
    },

    (err) => {
      console.warn('[Renderer] Model load error:', err.message);
      if (placeholder) {
        placeholder.querySelector('.placeholder-icon').textContent = '🧍';
        placeholder.querySelector('p').innerHTML = 'Place <code>avatar.glb</code><br>in <code>extension/models/</code>';
      }
    }
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// ANIMATION QUEUE PROCESSING
// ─────────────────────────────────────────────────────────────────────────────

// Finger-curl presets (radians about each finger's local X) for placeholder signs.
const PROC_HAND_SHAPES = [
  { i: 0,   m: 0,   r: 0,   p: 0,   t: 0   }, // flat hand (B)
  { i: 1.5, m: 1.5, r: 1.5, p: 1.5, t: 1.0 }, // fist (A/S)
  { i: 0,   m: 1.5, r: 1.5, p: 1.5, t: 1.0 }, // pointing (1)
  { i: 0,   m: 0,   r: 1.5, p: 1.5, t: 1.0 }, // peace (V)
  { i: 0.8, m: 0,   r: 0,   p: 0,   t: 0.8 }, // pinch (F)
  { i: 0,   m: 1.5, r: 1.5, p: 0,   t: 1.0 }, // ILY
];

const _fq = (a) => {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(a, 0, 0));
  return { x: q.x, y: q.y, z: q.z, w: q.w };
};

/**
 * Placeholder "signing-space" gesture for a word that has NO captured sign.
 * Starts from the rig-derived SIGN_POSE (hands at chest) and applies a
 * deterministic handshape + small wrist wobble per word, so unknown words read
 * as signing motion instead of a frozen T-pose.
 * NOTE: this is NOT real ISL — real signs come from mocap_ingest.py clips.
 */
function makeProceduralGesture(word) {
  word = String(word || '');
  let hash = 0;
  for (let i = 0; i < word.length; i++) hash = (Math.imul(31, hash) + word.charCodeAt(i)) | 0;
  const h  = Math.abs(hash);
  const sr = PROC_HAND_SHAPES[h % PROC_HAND_SHAPES.length];
  const sl = PROC_HAND_SHAPES[(h >> 3) % PROC_HAND_SHAPES.length];

  // small per-word variation on top of the correct signing base
  const wob = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(((h % 5) - 2) * 0.12, (((h >> 3) % 5) - 2) * 0.12, 0));
  const compose = (q) => {
    const out = new THREE.Quaternion(q.x, q.y, q.z, q.w).multiply(wob);
    return { x: out.x, y: out.y, z: out.z, w: out.w };
  };

  return {
    duration_ms: 700 + (h % 500),
    found: true,
    gloss: word,
    bones: {
      RightArm: SIGN_POSE.RightArm, RightForeArm: compose(SIGN_POSE.RightForeArm),
      LeftArm:  SIGN_POSE.LeftArm,  LeftForeArm:  compose(SIGN_POSE.LeftForeArm),
      RightHandIndex1: _fq(sr.i), RightHandMiddle1: _fq(sr.m), RightHandRing1: _fq(sr.r),
      RightHandPinky1: _fq(sr.p), RightHandThumb1: _fq(sr.t),
      LeftHandIndex1: _fq(sl.i), LeftHandMiddle1: _fq(sl.m), LeftHandRing1: _fq(sl.r),
      LeftHandPinky1: _fq(sl.p), LeftHandThumb1: _fq(sl.t),
    },
  };
}

/**
 * Called when a new isl_animation packet arrives from the backend.
 * Real captured signs play as-is; words with no sign data get a placeholder
 * signing-space gesture (never a frozen T-pose).
 */
function enqueuePacket(packet) {
  updateTranscript(packet.source_hindi, packet.emotion);
  renderGlossChips(packet.isl_glosses, packet.emotion);
  currentEmotion = packet.emotion || 'neutral';

  const seq = packet.skeletal_sequence;
  if (!seq || seq.length === 0) {
    // No glosses at all — mouth the raw words with placeholder signing
    for (const w of (packet.source_hindi || '').split(/\s+/).filter(Boolean)) {
      animQueue.push(makeProceduralGesture(w));
    }
  } else {
    for (const g of seq) {
      const hasData = g.found && ((g.frames && g.frames.length) || g.bones);
      animQueue.push(hasData ? g : makeProceduralGesture(g.gloss));
    }
  }

  if (statQueue) statQueue.textContent = animQueue.length;
}

/**
 * Main animation tick — called every render frame.
 * Advances through the animQueue, one gesture at a time.
 */
let gestureCountTotal = 0;

function tickAnimation(now) {
  // Check if current gesture is done
  if (activeGesture) {
    const elapsed = now - gestureStart;
    if (elapsed >= (activeGesture.duration_ms ?? 2500)) {
      activeGesture = null;
    }
  }

  // Pop next gesture from queue
  if (!activeGesture && animQueue.length > 0) {
    activeGesture = animQueue.shift();
    gestureStart  = now;
    gestureCountTotal++;
    if (statGestures) statGestures.textContent = gestureCountTotal;
    if (statQueue)    statQueue.textContent     = animQueue.length;

    // Build a lip-sync (mouthing) timeline for the word/gloss being signed
    visemeTimeline = buildVisemeTimeline(
      activeGesture.mouthing || activeGesture.gloss || '',
      activeGesture.duration_ms ?? 2500,
    );

    // Highlight active chip
    document.querySelectorAll('.gloss-chip').forEach(el => {
      el.classList.toggle('active', el.dataset.gloss === activeGesture.gloss);
    });
  }

  // Apply bone targets (morphs are driven entirely in tickMicroAnimations)
  if (activeGesture?.found) {
    if (activeGesture.frames && activeGesture.frames.length) {
      // Multi-frame motion capture clip — sample + interpolate by progress
      const dur = activeGesture.duration_ms ?? 2500;
      const p   = Math.min(1, (now - gestureStart) / dur);
      setTargetBones(sampleFrames(activeGesture.frames, p));
    } else if (activeGesture.bones) {
      // Legacy single static pose
      setTargetBones(activeGesture.bones);
    } else {
      clearTargetBones();
    }
  } else {
    clearTargetBones();
  }
}

// Scratch quaternions reused by sampleFrames to avoid per-frame allocation
const _qa = new THREE.Quaternion();
const _qb = new THREE.Quaternion();

/** Sample a frame array at normalized progress p∈[0,1], slerping between the
 *  two nearest keyframes. Returns a {boneName:{x,y,z,w}} dict. */
function sampleFrames(frames, p) {
  const n = frames.length;
  if (n === 1) return frames[0];
  const x  = p * (n - 1);
  const lo = Math.floor(x);
  const hi = Math.min(n - 1, lo + 1);
  const f  = x - lo;
  const a = frames[lo], b = frames[hi];
  const out = {};
  for (const k in a) {
    const qa = a[k], qb = b[k] || qa;
    _qa.set(qa.x, qa.y, qa.z, qa.w);
    _qb.set(qb.x, qb.y, qb.z, qb.w);
    _qa.slerp(_qb, f);
    out[k] = { x: _qa.x, y: _qa.y, z: _qa.z, w: _qa.w };
  }
  return out;
}

/**
 * Build a coarticulated viseme schedule for a word, spread across `duration` ms.
 * One viseme per (sampled) letter, capped to a natural ~11 visemes/sec, each
 * held for 70% of its slot then relaxed — giving a real talking mouth rhythm.
 */
function buildVisemeTimeline(word, duration) {
  const letters = String(word).toLowerCase().replace(/[^a-z]/g, '').split('');
  if (!letters.length) return [];
  const maxV = Math.max(1, Math.min(letters.length, Math.floor(duration / 90)));
  const slot = duration / maxV;
  const tl = [];
  for (let i = 0; i < maxV; i++) {
    const L = letters[Math.floor((i * letters.length) / maxV)];
    tl.push({
      v:     LETTER_VISEME[L] || 'E',
      start: i * slot,
      end:   (i + 0.7) * slot,
    });
  }
  return tl;
}

// ─────────────────────────────────────────────────────────────────────────────
// BONE ANIMATION
// ─────────────────────────────────────────────────────────────────────────────

/** Normalize a rig's bone name to a standard one by stripping a "mixamorig"
 *  prefix and a trailing "_<number>" suffix. "RightArm_039" → "RightArm". */
function normBone(n) {
  return n.replace(/^mixamorig:?/i, '').replace(/_\d+$/, '');
}

/** Resolve a standard bone name (e.g. "RightArm") to the actual THREE.Bone on
 *  the loaded model, whatever its real name. */
function getBone(name) {
  return boneMap[name] || boneNorm[name] || boneNorm[normBone(name)] || null;
}

/** Set target quaternions from a bones dict {standardBoneName: {x,y,z,w}}. */
function setTargetBones(bones) {
  for (const [name, q] of Object.entries(bones)) {
    const bone = getBone(name);
    if (!bone) continue;
    const key = bone.name;                    // key by the model's real bone name
    if (!targetBoneQuats[key]) targetBoneQuats[key] = new THREE.Quaternion();
    targetBoneQuats[key].set(q.x, q.y, q.z, q.w);
  }
}

/** Relax to the natural idle: arms hang down, everything else → rest. */
function clearTargetBones() {
  const idleKeys = new Set();
  for (const [name, q] of Object.entries(IDLE_POSE)) {
    const bone = getBone(name);
    if (!bone) continue;
    const key = bone.name;
    idleKeys.add(key);
    if (!targetBoneQuats[key]) targetBoneQuats[key] = new THREE.Quaternion();
    targetBoneQuats[key].set(q.x, q.y, q.z, q.w);
  }
  for (const name of Object.keys(targetBoneQuats)) {
    if (idleKeys.has(name)) continue;
    const rest = restQuats[name];
    if (rest) targetBoneQuats[name].copy(rest);
  }
}

/** Compute IDLE (arms down) + SIGN (hands at chest) local quaternions from the
 *  loaded model's own rest geometry — works for any rig, any rest pose. */
function computePoses() {
  if (!avatar) return;
  avatar.updateMatrixWorld(true);
  IDLE_POSE = {}; SIGN_POSE = {};
  const chain = [['RightArm', 'RightForeArm'], ['RightForeArm', 'RightHand'],
                 ['LeftArm', 'LeftForeArm'],   ['LeftForeArm', 'LeftHand']];
  const pPos = new THREE.Vector3(), cPos = new THREE.Vector3();
  const wq = new THREE.Quaternion(), pq = new THREE.Quaternion();

  for (const [bn, cn] of chain) {
    const bone = getBone(bn), child = getBone(cn), parent = getBone(bn)?.parent;
    if (!bone || !child || !parent) continue;
    bone.getWorldPosition(pPos); child.getWorldPosition(cPos);
    const restDir = cPos.clone().sub(pPos).normalize();
    bone.getWorldQuaternion(wq); parent.getWorldQuaternion(pq);
    const sx = restDir.x >= 0 ? 1 : -1;

    const mk = (tx, ty, tz) => {
      const target = new THREE.Vector3(tx, ty, tz).normalize();
      const delta  = new THREE.Quaternion().setFromUnitVectors(restDir, target);
      const desired = delta.multiply(wq);                       // world orientation
      const local  = pq.clone().invert().multiply(desired);     // → local rotation
      return { x: local.x, y: local.y, z: local.z, w: local.w };
    };

    const isFore = bn.includes('Fore');
    IDLE_POSE[bn] = isFore ? mk(sx * 0.18, -1, 0.18)   : mk(sx * 0.30, -1, 0.10);
    SIGN_POSE[bn] = isFore ? mk(-sx * 0.45, 0.35, 1.0) : mk(sx * 0.35, -0.55, 0.85);
  }
}

/** Slerp all bones toward their targets — called every frame */
function interpolateBones() {
  for (const [name, target] of Object.entries(targetBoneQuats)) {
    const bone = boneMap[name];
    if (!bone) continue;
    bone.quaternion.slerp(target, SLERP_BONE);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// MORPH TARGET ANIMATION (face meshes)
// ─────────────────────────────────────────────────────────────────────────────

/** Reduce a raw morph-dict key to its bare "core" name for matching.
 *  "h_expressions.RbrowUp_h" → "RbrowUp" ; "t_AE_AA_h" → "AE_AA" ;
 *  "OutMiddle_tg_h" → "OutMiddle". */
function morphCore(key) {
  let c = key.includes('.') ? key.slice(key.lastIndexOf('.') + 1) : key;
  if (c.startsWith('t_')) c = c.slice(2);
  c = c.replace(/_tg_h$/, '').replace(/_h$/, '').replace(/_tg$/, '');
  return c;
}

/** Build suffix → [{influences, idx}] across all face meshes (run once). */
function buildMorphIndex() {
  morphIndex = {};
  for (const mesh of facesMeshes) {
    const dict = mesh.morphTargetDictionary;
    if (!dict || !mesh.morphTargetInfluences) continue;
    for (const [k, idx] of Object.entries(dict)) {
      const core = morphCore(k);
      (morphIndex[core] ??= []).push({ influences: mesh.morphTargetInfluences, idx });
    }
  }
  morphResolved = true;
  const missing = MANAGED_MORPHS.filter(s => !morphIndex[s]);
  console.log(`[Renderer] Morph index built: ${Object.keys(morphIndex).length} channels.`
    + (missing.length ? ` Missing (ok if optional): ${missing.join(', ')}` : ''));
}

/** Lerp every managed morph toward its target (0 if absent) — called per frame. */
function interpolateMorphs() {
  if (!morphResolved) {
    if (!facesMeshes.length) return;
    buildMorphIndex();
  }
  for (const suffix of MANAGED_MORPHS) {
    const hits = morphIndex[suffix];
    if (!hits) continue;
    const target = targetMorphs[suffix] ?? 0;
    for (const { influences, idx } of hits) {
      influences[idx] += (target - influences[idx]) * SLERP_MORPH;
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// MICRO ANIMATIONS (Procedural Lip Sync, Blinking, Breathing)
// ─────────────────────────────────────────────────────────────────────────────

function tickMicroAnimations(now) {
  // Rebuild morph targets fresh each frame: expression → viseme → blink.
  targetMorphs = {};

  const setChannel = (channel, value) => {
    for (const part of (EXPRESSION_PARTS[channel] ?? [channel])) targetMorphs[part] = value;
  };

  // 1. Emotional expression (base layer)
  const expr = EMOTION_EXPRESSION[currentEmotion] ?? EMOTION_EXPRESSION.neutral;
  for (const [channel, value] of Object.entries(expr)) setChannel(channel, value);

  // 2. Real phoneme lip-sync (mouthing) — only while a gesture is active
  //    (in overlay mode, freeze the mouth when the video is paused).
  if (activeGesture && visemeTimeline.length && !(PLAYBACK_MODE && !videoPlaying)) {
    const t = now - gestureStart;
    const cur = visemeTimeline.find(s => t >= s.start && t < s.end);
    if (cur) {
      for (const morph of (VISEME_MORPH[cur.v] ?? [])) targetMorphs[morph] = 0.9;
      // small jaw opening so the mouth reads as "speaking", not just shaping
      setChannel('MouthOpen', 0.18);
    }
  }

  // 3. Blinking (overrides eyelids)
  if (now - lastBlinkTime > nextBlinkDelay) {
    lastBlinkTime = now;
    nextBlinkDelay = 2000 + Math.random() * 4000;
  }
  const blinkPhase = now - lastBlinkTime;
  if (blinkPhase < 150) {
    const blinkAmt = Math.sin((blinkPhase / 150) * Math.PI);
    for (const part of BLINK_PARTS) targetMorphs[part] = blinkAmt;
  }

  // 4. Breathing (additive spine sway)
  const spine = getBone('Spine') || getBone('Spine1');
  if (spine) {
    const key = spine.name, restSpine = restQuats[key];
    if (restSpine) {
      if (!targetBoneQuats[key]) targetBoneQuats[key] = new THREE.Quaternion();
      const breathOffset = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(Math.sin(now * 0.002) * 0.03, 0, 0));
      targetBoneQuats[key].copy(restSpine).multiply(breathOffset);
    }
  }

  // 5. Gentle head motion for liveliness (so she never looks frozen)
  const neck = getBone('Neck');
  if (neck) {
    const key = neck.name, restNeck = restQuats[key];
    if (restNeck) {
      if (!targetBoneQuats[key]) targetBoneQuats[key] = new THREE.Quaternion();
      const sway = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(Math.sin(now * 0.0008) * 0.04, Math.sin(now * 0.0011) * 0.05, 0));
      targetBoneQuats[key].copy(restNeck).multiply(sway);
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIMELINE PLAYBACK (overlay mode) — drive signs by the video's currentTime
// ─────────────────────────────────────────────────────────────────────────────

let timelineData   = null;        // {signbank, events, segments}
let videoTime      = 0;           // seconds — pushed from content.js
let videoPlaying   = false;
let activeEventIdx = -1;
let activeSegId    = -1;

async function loadTimeline() {
  try {
    const res = await fetch(TIMELINE_URL);
    timelineData = await res.json();
    console.log(`[Renderer] Timeline loaded: ${timelineData.events.length} events, `
      + `${Object.keys(timelineData.signbank).length} signs.`);
    if (statQueue) statQueue.textContent = timelineData.events.length;
  } catch (e) {
    console.warn('[Renderer] Failed to load timeline.json', e);
  }
}

/** Binary search: rightmost event whose start <= t. Returns -1 if before all. */
function findEventIdx(t) {
  const ev = timelineData.events;
  let lo = 0, hi = ev.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (ev[mid].start <= t) { ans = mid; lo = mid + 1; } else { hi = mid - 1; }
  }
  return ans;
}

const IDLE_GAP_S = 1.2;   // only relax to rest if the pause is longer than this

function tickTimeline(now) {
  if (!timelineData) { clearTargetBones(); return; }
  const ev = timelineData.events;
  let idx = findEventIdx(videoTime);
  // Past this event's end → we're in a gap between signs.
  if (idx >= 0 && videoTime >= ev[idx].end) idx = -1;

  if (idx !== activeEventIdx) {
    activeEventIdx = idx;
    if (idx >= 0) {
      const e    = ev[idx];
      const clip = timelineData.signbank[e.gloss];
      activeGesture  = { ...clip, found: true, gloss: e.gloss };
      gestureStart   = now;
      currentEmotion = e.emotion || 'neutral';
      visemeTimeline = buildVisemeTimeline(
        clip.mouthing || e.gloss, (e.end - e.start) * 1000);
      gestureCountTotal++;
      if (statGestures) statGestures.textContent = gestureCountTotal;

      // Update transcript + gloss chips when the SEGMENT changes.
      if (e.seg_id !== activeSegId) {
        activeSegId = e.seg_id;
        const seg = timelineData.segments[e.seg_id];
        if (seg) { updateTranscript(seg.hindi, e.emotion); renderGlossChips(seg.gloss, e.emotion); }
      }
      document.querySelectorAll('.gloss-chip').forEach(el =>
        el.classList.toggle('active', el.dataset.gloss === e.gloss));
    } else {
      activeGesture = null;
    }
  }

  // Apply bones sampled at the video's progress THROUGH this sign.
  if (activeGesture && activeEventIdx >= 0) {
    const e = ev[activeEventIdx];
    const p = Math.min(1, Math.max(0, (videoTime - e.start) / Math.max(0.001, e.end - e.start)));
    if (activeGesture.frames && activeGesture.frames.length) {
      setTargetBones(sampleFrames(activeGesture.frames, p));
    }
  } else {
    // In a gap. Hold the last sign's pose through SHORT gaps so signing flows
    // seamlessly; only relax to rest during a long pause (intro/outro/silence).
    const nextIdx = idx + 1;                       // findEventIdx returns rightmost start<=t
    const nextStart = nextIdx < ev.length ? ev[nextIdx].start : Infinity;
    const beforeFirst = videoTime < ev[0].start;
    const gapToNext = nextStart - videoTime;
    if (beforeFirst || gapToNext > IDLE_GAP_S) clearTargetBones();
    // else: leave targetBoneQuats as-is → the avatar holds the previous pose.
  }
}

// Video time is pushed from the YouTube page (content.js) via postMessage.
if (typeof window !== 'undefined') {
  window.addEventListener('message', (e) => {
    const d = e.data;
    if (!d || d.type !== 'SB_VIDEO_TIME') return;
    videoTime    = d.t || 0;
    videoPlaying = !!d.playing;
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// RENDER LOOP (60 fps)
// ─────────────────────────────────────────────────────────────────────────────

function renderLoop() {
  const delta = clock.getDelta();
  const now   = performance.now();

  if (mixer) mixer.update(delta);

  if (PLAYBACK_MODE) tickTimeline(now); else tickAnimation(now);
  tickMicroAnimations(now);
  interpolateBones();
  interpolateMorphs();

  // FPS counter
  frameCount++;
  const elapsed = now - lastFpsTime;
  if (elapsed > 1000) {
    if (statFps) statFps.textContent = Math.round((frameCount * 1000) / elapsed);
    frameCount = 0;
    lastFpsTime = now;
  }

  renderer.render(scene, camera);
}

// ─────────────────────────────────────────────────────────────────────────────
// WEBSOCKET — /ws/renderer
// ─────────────────────────────────────────────────────────────────────────────

function connectRendererWS() {
  if (ws && ws.readyState <= WebSocket.OPEN) return;
  setConnUI('connecting');

  ws = new WebSocket(WS_RENDERER_URL);

  ws.onopen = () => {
    setConnUI('connected');
    console.log('[Renderer] WS connected to', WS_RENDERER_URL);
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data !== 'string') return;
    try {
      const packet = JSON.parse(ev.data);
      if (packet.type === 'isl_animation') enqueuePacket(packet);
    } catch (e) {
      console.warn('[Renderer] Malformed WS message', e);
    }
  };

  ws.onerror  = () => setConnUI('error');
  ws.onclose  = () => {
    setConnUI('error');
    setTimeout(connectRendererWS, RECONNECT_DELAY);
  };
}

// Also listen for messages relayed from content.js via background.js
chrome.runtime.onMessage.addListener((message) => {
  if (message.type === 'FROM_BACKEND') {
    const payload = message.payload;
    if (payload?.type === 'isl_animation') enqueuePacket(payload);
    if (payload?.type === 'transcript_result') {
      updateTranscript(payload.hindi_text, payload.detected_emotion);
    }
    if (payload?.type === 'transcript_partial') {
      updateTranscript(payload.hindi_text, null);   // live, low-latency display
    }
  }
});

// ─────────────────────────────────────────────────────────────────────────────
// UI HELPERS
// ─────────────────────────────────────────────────────────────────────────────

const EMOTION_EMOJI = {
  neutral:'😐', questioning:'🤔', excited:'🤩', angry:'😠',
  happy:'😊', sad:'😢', surprised:'😲', fearful:'😨',
};

function updateTranscript(hindi, emotion) {
  if (transcriptEl) {
    transcriptEl.textContent = hindi || '';
    transcriptEl.classList.toggle('active', !!hindi);
  }
  if (emotionBadge && emotion) {
    emotionBadge.textContent = `${EMOTION_EMOJI[emotion] ?? '💬'} ${emotion}`;
    emotionBadge.classList.add('visible');
  }
}

function renderGlossChips(glosses, emotion) {
  if (!glossRibbon) return;
  glossRibbon.innerHTML = '';
  for (const g of (glosses ?? [])) {
    const chip = Object.assign(document.createElement('div'), {
      className: 'gloss-chip', textContent: g,
    });
    chip.dataset.gloss = g;
    glossRibbon.appendChild(chip);
  }
}

function setConnUI(state) {
  if (!connStatus) return;
  connStatus.className = state;
  connLabel.textContent = { connected:'Connected', error:'Disconnected', connecting:'Connecting…' }[state] ?? 'Disconnected';
}

// ─────────────────────────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────────────────────────

initScene();
if (PLAYBACK_MODE) {
  console.log('[Renderer] PLAYBACK (overlay) mode — driving from timeline.json.');
  loadTimeline();
} else {
  connectRendererWS();
}
setupAvatarPicker();

// ─────────────────────────────────────────────────────────────────────────────
// AVATAR PICKER — personalization (default model or any Ready Player Me avatar)
// ─────────────────────────────────────────────────────────────────────────────
function setupAvatarPicker() {
  const sel      = document.getElementById('avatar-select');
  const urlInput = document.getElementById('avatar-url');
  const applyBtn = document.getElementById('avatar-apply');

  const storage = (typeof chrome !== 'undefined' && chrome.storage) ? chrome.storage.local : null;

  // Restore the saved avatar choice (or default)
  if (storage) {
    storage.get(['avatarSrc'], (res) => {
      let saved = res?.avatarSrc;
      // Never restore the old morph-less default — it would silently disable
      // lip-sync + emotion again.
      if (saved && /woman\.glb/i.test(saved)) saved = null;
      if (saved && saved !== MODEL_PATH) {
        if (sel) sel.value = 'custom';
        if (urlInput) { urlInput.style.display = ''; urlInput.value = saved; }
        loadAvatar(saved);
      } else {
        loadAvatar(MODEL_PATH);
      }
    });
  } else {
    loadAvatar(MODEL_PATH);
  }

  sel?.addEventListener('change', () => {
    if (urlInput) urlInput.style.display = sel.value === 'custom' ? '' : 'none';
  });

  applyBtn?.addEventListener('click', () => {
    let src = sel?.value === 'custom' ? (urlInput?.value || '').trim() : (sel?.value || MODEL_PATH);
    if (!src) return;
    // Ready Player Me: make sure the morphs we drive (visemes + ARKit) are exported
    if (/readyplayer\.me\/.*\.glb/i.test(src) && !/morphTargets=/i.test(src)) {
      src += (src.includes('?') ? '&' : '?') + 'morphTargets=ARKit,Oculus%20Visemes&pose=A&textureAtlas=1024';
    }
    storage?.set({ avatarSrc: src });
    loadAvatar(src);
  });
}
