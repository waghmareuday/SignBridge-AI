/**
 * sidepanel.js — SignBridge AI Chrome Extension
 * ================================================
 * Responsibilities:
 *   1. Audio capture (AudioWorklet → PCM-16 / 16 kHz) → WebSocket
 *   2. Three.js scene + Mixamo-rigged GLB avatar
 *   3. Receive ISL timeline JSON from backend
 *   4. Animate hand/finger bones via Quaternion.slerp at 60 fps
 */

import * as THREE             from 'three';
import { GLTFLoader }         from 'three/addons/loaders/GLTFLoader.js';

// ─────────────────────────────────────────────────────────────────────────────
// CONFIG
// ─────────────────────────────────────────────────────────────────────────────

const SAMPLE_RATE         = 16_000;           // Hz – matches backend expectation
const GESTURE_DURATION_MS = 2_500;            // ms to hold each gloss pose
const SLERP_ALPHA         = 0.09;             // interpolation speed per frame
const MODEL_PATH          = 'models/avatar.glb';

// Standard Mixamo hand-bone names (works with Soldier.glb and ReadyPlayerMe)
const HAND_BONE_NAMES = {
  wrist  : 'RightHand',
  thumb  : ['RightHandThumb1',  'RightHandThumb2',  'RightHandThumb3'],
  index  : ['RightHandIndex1',  'RightHandIndex2',  'RightHandIndex3'],
  middle : ['RightHandMiddle1', 'RightHandMiddle2', 'RightHandMiddle3'],
  ring   : ['RightHandRing1',   'RightHandRing2',   'RightHandRing3'],
  pinky  : ['RightHandPinky1',  'RightHandPinky2',  'RightHandPinky3'],
  // Upper limb (optional – driven from wrist landmark 0)
  forearm: 'RightForeArm',
  arm    : 'RightArm',
};

// MediaPipe landmark index ranges per finger
const LM_CHAINS = {
  thumb : [0, 1, 2, 3, 4],
  index : [0, 5, 6, 7, 8],
  middle: [0, 9, 10, 11, 12],
  ring  : [0, 13, 14, 15, 16],
  pinky : [0, 17, 18, 19, 20],
};

// ─────────────────────────────────────────────────────────────────────────────
// STATE
// ─────────────────────────────────────────────────────────────────────────────

// WebSocket
let ws            = null;
let wsUrl         = 'ws://localhost:8000/ws/audio';
let reconnectTimer= null;

// Audio
let audioCtx      = null;
let mediaStream   = null;
let workletNode   = null;
let isRecording   = false;

// Stats
let chunkCount    = 0;
let gestureCount  = 0;
let fpsCounter    = 0;
let lastFpsTime   = performance.now();

// Three.js
let scene, camera, renderer, clock, mixer;
let avatar        = null;        // THREE.Object3D root
let skeleton      = null;        // THREE.Skeleton
let boneMap       = {};          // boneName → THREE.Bone
let idleAction    = null;        // AnimationAction for 'idle'/'Idle'/'TPose'
let modelLoaded   = false;

// Gesture animation queue
let gestureQueue  = [];          // array of gesture objects from backend
let activeGesture = null;        // currently animating gesture
let gestureStart  = 0;           // performance.now() when it started
let targetQuats   = {};          // boneName → THREE.Quaternion (target)
let restQuats     = {};          // boneName → THREE.Quaternion (rest pose)

// ─────────────────────────────────────────────────────────────────────────────
// DOM REFS
// ─────────────────────────────────────────────────────────────────────────────

const $ = id => document.getElementById(id);
const canvasEl      = $('three-canvas');
const canvasWrap    = $('canvas-wrap');
const btnRecord     = $('btn-record');
const btnIcon       = $('btn-icon');
const btnLabel      = $('btn-label');
const inputServer   = $('input-server');
const connStatus    = $('conn-status');
const connLabel     = $('conn-label');
const transcriptEl  = $('transcript-text');
const glossRibbon   = $('gloss-ribbon');
const emotionBadge  = $('emotion-badge');
const placeholder   = $('model-placeholder');
const statChunks    = $('stat-chunks');
const statGestures  = $('stat-gestures');
const statFps       = $('stat-fps');


// ─────────────────────────────────────────────────────────────────────────────
// UTILITIES
// ─────────────────────────────────────────────────────────────────────────────

/** Convert a MediaPipe landmark {x,y,z} to a THREE.Vector3 in scene space */
function lmToVec3(lm, scale = 0.25) {
  return new THREE.Vector3(
    (lm.x - 0.5) *  scale,   // 0–1  →  −0.125 … +0.125
    (lm.y - 0.5) * -scale,   // flip Y (image Y is down)
    (lm.z       ) * -scale,  // depth (MediaPipe z is 0 at wrist)
  );
}

/**
 * Compute the quaternion that rotates the +Y axis to point along (end − start).
 * This is the canonical "align bone with vector" operation.
 */
const _UP    = new THREE.Vector3(0, 1, 0);
const _tmpQ  = new THREE.Quaternion();
const _tmpV  = new THREE.Vector3();

function directionQuaternion(start, end) {
  _tmpV.subVectors(end, start);
  if (_tmpV.lengthSq() < 1e-10) return _tmpQ.identity();
  _tmpV.normalize();
  return new THREE.Quaternion().setFromUnitVectors(_UP, _tmpV);
}

/** Compute bend angle (0 = straight, π = fully curled) at joint B. */
function bendAngle(A, B, C) {
  const v1 = new THREE.Vector3().subVectors(A, B).normalize();
  const v2 = new THREE.Vector3().subVectors(C, B).normalize();
  return Math.acos(Math.max(-1, Math.min(1, v1.dot(v2))));
}

// ─────────────────────────────────────────────────────────────────────────────
// THREE.JS SCENE SETUP
// ─────────────────────────────────────────────────────────────────────────────

function initScene() {
  clock = new THREE.Clock();

  // Renderer
  renderer = new THREE.WebGLRenderer({ canvas: canvasEl, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
  renderer.toneMapping       = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.setClearColor(0x000000, 0);

  // Scene
  scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x06060f, 0.12);

  // Camera
  camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(0, 1.5, 2.8);
  camera.lookAt(0, 1.0, 0);

  // Lighting
  const ambient = new THREE.AmbientLight(0x8888cc, 0.6);
  scene.add(ambient);

  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(2, 4, 3);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  scene.add(sun);

  // Rim light (electric cyan from the left)
  const rim = new THREE.DirectionalLight(0x38bdf8, 0.8);
  rim.position.set(-3, 2, -2);
  scene.add(rim);

  // Accent under-fill (purple)
  const fill = new THREE.PointLight(0x7c6dfa, 1.2, 4);
  fill.position.set(0, -0.5, 1.5);
  scene.add(fill);

  // Floor reflector
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(1.5, 64),
    new THREE.MeshStandardMaterial({
      color: 0x0d0d20, metalness: 0.4, roughness: 0.8,
    })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  resizeRenderer();
  window.addEventListener('resize', resizeRenderer);

  // Start render loop
  renderer.setAnimationLoop(renderLoop);
}

function resizeRenderer() {
  const w = canvasWrap.clientWidth;
  const h = canvasWrap.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}


// ─────────────────────────────────────────────────────────────────────────────
// AVATAR LOADING
// ─────────────────────────────────────────────────────────────────────────────

function loadAvatar() {
  const loader = new GLTFLoader();

  loader.load(
    MODEL_PATH,

    // ── onLoad ──────────────────────────────────────────────
    (gltf) => {
      avatar = gltf.scene;
      avatar.traverse(obj => {
        if (obj.isMesh) {
          obj.castShadow    = true;
          obj.receiveShadow = true;
          // Give mesh a subtle emissive for the neon look
          if (obj.material?.isMeshStandardMaterial) {
            obj.material.envMapIntensity = 0.5;
          }
        }
      });

      // Auto-scale: fit avatar to ~2 m height in scene
      const box    = new THREE.Box3().setFromObject(avatar);
      const height = box.max.y - box.min.y;
      const scale  = 2.0 / height;
      avatar.scale.setScalar(scale);

      // Centre at origin on floor
      box.setFromObject(avatar);
      avatar.position.y -= box.min.y;

      scene.add(avatar);
      placeholder.style.display = 'none';

      // ── Build bone map ──────────────────────────────────
      skeleton = null;
      boneMap  = {};
      avatar.traverse(obj => {
        if (obj.isSkinnedMesh && !skeleton) skeleton = obj.skeleton;
        if (obj.isBone) boneMap[obj.name] = obj;
      });

      // Store rest quaternions for interpolation back to idle
      for (const name of Object.values(boneMap).map(b => b.name)) {
        restQuats[name] = boneMap[name].quaternion.clone();
      }

      // ── Play idle animation ─────────────────────────────
      mixer = new THREE.AnimationMixer(avatar);
      const idleClip = gltf.animations.find(
        a => /idle|tpose|stand/i.test(a.name)
      ) ?? gltf.animations[0];

      if (idleClip) {
        idleAction = mixer.clipAction(idleClip);
        idleAction.play();
      }

      modelLoaded = true;
      console.log('[SignBridge] Avatar loaded. Bones found:', Object.keys(boneMap).length);
    },

    // ── onProgress ──────────────────────────────────────────
    (xhr) => {
      const pct = Math.round((xhr.loaded / (xhr.total || 1)) * 100);
      placeholder.querySelector('p').textContent = `Loading avatar… ${pct}%`;
    },

    // ── onError ─────────────────────────────────────────────
    (err) => {
      console.warn('[SignBridge] Avatar not found at', MODEL_PATH, err.message);
      placeholder.querySelector('.placeholder-icon').textContent = '🧍';
      placeholder.querySelector('p').innerHTML =
        `Place <code>avatar.glb</code> in<br><code>extension/models/</code>`;
    }
  );
}


// ─────────────────────────────────────────────────────────────────────────────
// GESTURE ANIMATION SYSTEM
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Receive a timeline payload from the backend WebSocket and queue each gesture.
 * payload shape:
 * {
 *   type: 'isl_timeline',
 *   source_hindi: string,
 *   emotion: string,
 *   glosses: string[],
 *   gestures: Array<{ order, gloss, emotion, found, coordinates }>
 * }
 */
function enqueueTimeline(payload) {
  // Update transcript
  setTranscript(payload.source_hindi, payload.emotion);

  // Render gloss chips
  renderGlossChips(payload.glosses);

  // Push gestures (only those with coordinate data first; nulls are idle)
  for (const g of payload.gestures) {
    gestureQueue.push(g);
  }
}

/** Advance through the gesture queue on each render frame. */
function tickGestureQueue(now) {
  // If nothing active, pop next from queue
  if (!activeGesture) {
    if (gestureQueue.length === 0) return;
    activeGesture = gestureQueue.shift();
    gestureStart  = now;
    gestureCount++;
    statGestures.textContent = gestureCount;

    // Highlight active gloss chip
    document.querySelectorAll('.gloss-chip').forEach((el, i) => {
      el.classList.toggle('active', el.dataset.gloss === activeGesture.gloss);
    });
  }

  const elapsed = now - gestureStart;

  if (activeGesture.found && activeGesture.coordinates?.landmarks) {
    // ── Drive hand bones from landmark data ───────────────
    applyLandmarks(activeGesture.coordinates.landmarks);
  } else {
    // ── No data → smoothly return to rest pose ────────────
    returnToRest();
  }

  // Gesture duration expired → clear and pick next on next tick
  if (elapsed >= GESTURE_DURATION_MS) {
    activeGesture = null;
  }
}

/**
 * Given 21 MediaPipe hand landmarks, compute and slerp toward the
 * corresponding bone quaternions for each finger joint.
 */
function applyLandmarks(landmarks) {
  if (!modelLoaded || !Object.keys(boneMap).length) return;

  const vecs = landmarks.map(lm => lmToVec3(lm));

  // ── Finger-by-finger bend animation ──────────────────────
  const fingers = {
    thumb : { bones: HAND_BONE_NAMES.thumb,  chain: LM_CHAINS.thumb  },
    index : { bones: HAND_BONE_NAMES.index,  chain: LM_CHAINS.index  },
    middle: { bones: HAND_BONE_NAMES.middle, chain: LM_CHAINS.middle },
    ring  : { bones: HAND_BONE_NAMES.ring,   chain: LM_CHAINS.ring   },
    pinky : { bones: HAND_BONE_NAMES.pinky,  chain: LM_CHAINS.pinky  },
  };

  for (const [, { bones, chain }] of Object.entries(fingers)) {
    for (let seg = 0; seg < bones.length; seg++) {
      const bone = boneMap[bones[seg]];
      if (!bone) continue;

      // Joint indices: prev = chain[seg], curr = chain[seg+1], next = chain[seg+2]
      const iPrev = chain[seg];
      const iCurr = chain[seg + 1];
      const iNext = chain[seg + 2];

      if (iNext === undefined) continue;   // tip segment – skip

      // Bend angle at the current joint
      const angle = bendAngle(vecs[iPrev], vecs[iCurr], vecs[iNext]);
      // Map: π (fully straight) → 0 rotation; 0 (curled back) → ~0 rotation
      const flex = Math.max(0, Math.PI - angle) * 0.6;  // scale for realism

      // Rotate around local X axis (flex/extend)
      const target = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(flex, 0, 0)
      );

      bone.quaternion.slerp(target, SLERP_ALPHA);
    }
  }

  // ── Wrist orientation from palm landmarks 0, 5, 17 ───────
  const wrist = boneMap[HAND_BONE_NAMES.wrist];
  if (wrist && vecs.length >= 21) {
    const palmForward = new THREE.Vector3().subVectors(vecs[9],  vecs[0]).normalize();
    const palmRight   = new THREE.Vector3().subVectors(vecs[17], vecs[5]).normalize();
    const palmUp      = new THREE.Vector3().crossVectors(palmRight, palmForward).normalize();

    const m = new THREE.Matrix4().makeBasis(palmRight, palmUp, palmForward);
    const target = new THREE.Quaternion().setFromRotationMatrix(m);
    wrist.quaternion.slerp(target, SLERP_ALPHA);
  }
}

/** Smoothly interpolate all driven bones back toward their rest quaternions. */
function returnToRest() {
  if (!modelLoaded) return;
  const allBoneNames = [
    HAND_BONE_NAMES.wrist,
    ...HAND_BONE_NAMES.thumb,
    ...HAND_BONE_NAMES.index,
    ...HAND_BONE_NAMES.middle,
    ...HAND_BONE_NAMES.ring,
    ...HAND_BONE_NAMES.pinky,
  ];
  for (const name of allBoneNames) {
    const bone = boneMap[name];
    const rest = restQuats[name];
    if (bone && rest) bone.quaternion.slerp(rest, SLERP_ALPHA * 0.5);
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// RENDER LOOP
// ─────────────────────────────────────────────────────────────────────────────

function renderLoop() {
  const delta = clock.getDelta();
  const now   = performance.now();

  // Advance idle animation
  if (mixer) mixer.update(delta);

  // Gesture animation
  tickGestureQueue(now);

  // FPS counter (update every 30 frames)
  fpsCounter++;
  if (fpsCounter >= 30) {
    const elapsed = now - lastFpsTime;
    statFps.textContent = Math.round(30000 / elapsed);
    lastFpsTime = now;
    fpsCounter  = 0;
  }

  renderer.render(scene, camera);
}


// ─────────────────────────────────────────────────────────────────────────────
// UI HELPERS
// ─────────────────────────────────────────────────────────────────────────────

const EMOTION_EMOJI = {
  neutral      : '😐',
  questioning  : '🤔',
  happy        : '😊',
  excited      : '🤩',
  angry        : '😠',
  sad          : '😢',
  surprised    : '😲',
  fearful      : '😨',
  disgusted    : '🤢',
  unknown      : '❓',
};

function setTranscript(hindi, emotion) {
  transcriptEl.textContent = hindi || '';
  transcriptEl.classList.toggle('active', !!hindi);

  if (emotion) {
    const emoji = EMOTION_EMOJI[emotion] ?? '💬';
    emotionBadge.textContent = `${emoji} ${emotion}`;
    emotionBadge.classList.add('visible');
  }
}

function renderGlossChips(glosses) {
  glossRibbon.innerHTML = '';
  for (const g of (glosses ?? [])) {
    const chip = document.createElement('div');
    chip.className    = 'gloss-chip';
    chip.dataset.gloss = g;
    chip.textContent  = g;
    glossRibbon.appendChild(chip);
  }
}

function setConnected(state) {
  // state: 'connected' | 'error' | 'connecting' | ''
  connStatus.className = `${state}`;
  const labels = {
    connected  : 'Connected',
    error      : 'Disconnected',
    connecting : 'Connecting…',
    ''         : 'Disconnected',
  };
  connLabel.textContent = labels[state] ?? 'Disconnected';
}

function setRecordingUI(recording) {
  isRecording = recording;
  btnRecord.classList.toggle('recording', recording);
  btnIcon.textContent  = recording ? '⏹️' : '🎙️';
  btnLabel.textContent = recording ? 'Stop Listening' : 'Start Listening';
}


// ─────────────────────────────────────────────────────────────────────────────
// WEBSOCKET MANAGER
// ─────────────────────────────────────────────────────────────────────────────

function connectWS() {
  if (ws && ws.readyState <= WebSocket.OPEN) return;

  setConnected('connecting');
  ws = new WebSocket(wsUrl);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    setConnected('connected');
    console.log('[WS] Connected to', wsUrl);
    clearTimeout(reconnectTimer);
  };

  ws.onmessage = (e) => {
    if (typeof e.data !== 'string') return;
    try {
      const payload = JSON.parse(e.data);
      if (payload.type === 'isl_timeline') {
        enqueueTimeline(payload);
      }
    } catch (err) {
      console.warn('[WS] Non-JSON message ignored', err);
    }
  };

  ws.onerror  = () => setConnected('error');
  ws.onclose  = () => {
    setConnected('error');
    // Auto-reconnect every 3 s while recording
    if (isRecording) {
      reconnectTimer = setTimeout(connectWS, 3000);
    }
  };
}

function disconnectWS() {
  clearTimeout(reconnectTimer);
  if (ws) { ws.close(); ws = null; }
  setConnected('');
}

function sendAudioChunk(arrayBuffer) {
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(arrayBuffer);
    chunkCount++;
    statChunks.textContent = chunkCount;
  }
}


// ─────────────────────────────────────────────────────────────────────────────
// AUDIO PIPELINE
// ─────────────────────────────────────────────────────────────────────────────

async function startRecording() {
  try {
    wsUrl       = inputServer.value.trim() || wsUrl;
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount    : 1,
        sampleRate      : SAMPLE_RATE,
        echoCancellation: true,
        noiseSuppression: true,
      }
    });

    audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });

    // Register the AudioWorklet processor (must be a file URL)
    await audioCtx.audioWorklet.addModule('audio-processor.js');

    const source  = audioCtx.createMediaStreamSource(mediaStream);
    workletNode   = new AudioWorkletNode(audioCtx, 'pcm-processor');

    workletNode.port.onmessage = (e) => {
      if (e.data.type === 'pcm') {
        sendAudioChunk(e.data.buffer);
      }
    };

    source.connect(workletNode);
    // Do NOT connect workletNode → destination (avoids mic feedback)

    connectWS();
    setRecordingUI(true);
    btnRecord.disabled = false;

  } catch (err) {
    console.error('[Audio] Failed to start recording:', err);
    alert(`Microphone error: ${err.message}\nEnsure you granted microphone permission.`);
    btnRecord.disabled = false;
  }
}

async function stopRecording() {
  // Stop audio worklet
  if (workletNode) { workletNode.disconnect(); workletNode = null; }
  if (audioCtx)    { await audioCtx.close();   audioCtx   = null; }

  // Stop mic tracks
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
  }

  disconnectWS();
  setRecordingUI(false);

  // Clear visual state
  transcriptEl.textContent = 'Waiting for speech…';
  transcriptEl.classList.remove('active');
  emotionBadge.classList.remove('visible');
  glossRibbon.innerHTML = '';
  gestureQueue  = [];
  activeGesture = null;
}


// ─────────────────────────────────────────────────────────────────────────────
// EVENT LISTENERS
// ─────────────────────────────────────────────────────────────────────────────

btnRecord.addEventListener('click', async () => {
  btnRecord.disabled = true;
  if (isRecording) {
    await stopRecording();
  } else {
    await startRecording();
  }
  // re-enabled inside start/stop functions after async ops
  btnRecord.disabled = false;
});

inputServer.addEventListener('change', () => {
  wsUrl = inputServer.value.trim();
});


// ─────────────────────────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────────────────────────

(function init() {
  initScene();
  loadAvatar();

  // Check mic permission status to set button state
  navigator.permissions?.query({ name: 'microphone' }).then(result => {
    const denied = result.state === 'denied';
    btnLabel.textContent  = denied ? 'Mic Access Denied' : 'Start Listening';
    btnRecord.disabled    = denied;
    result.addEventListener('change', () => {
      btnRecord.disabled   = result.state === 'denied';
      btnLabel.textContent = result.state === 'denied' ? 'Mic Access Denied' : 'Start Listening';
    });
  }).catch(() => {
    // permissions API not available → just enable the button
    btnLabel.textContent = 'Start Listening';
    btnRecord.disabled   = false;
  });
})();
