/**
 * content.js — SignBridge AI YouTube Hook
 * =========================================
 * Injected into https://www.youtube.com/watch* pages.
 *
 * Captures YouTube video audio using an AudioWorkletNode and streams it
 * to the backend via WebSockets in real-time.
 */

(function () {
  'use strict';

  // ── Config ─────────────────────────────────────────────────────────────────
  const WS_URL                  = 'ws://localhost:8000/ws/audio';
  const SAMPLE_RATE             = 16_000;          // Hz

  // ── State ──────────────────────────────────────────────────────────────────
  let videoEl      = null;
  let audioCtx     = null;
  let sourceNode   = null;
  let workletNode  = null;
  let ws           = null;
  let btn          = null;

  let isTranslating = false;
  let chunkOffset   = 0;         // seconds — tracking video time

  // ── Helpers ────────────────────────────────────────────────────────────────
  const log  = (m) => console.log( `%c[SignBridge ${new Date().toLocaleTimeString()}] ${m}`, 'color:#7c6dfa;font-weight:bold');
  const warn = (m) => console.warn(`[SignBridge WARN] ${m}`);

  // ── WebSocket ──────────────────────────────────────────────────────────────
  function connectWS () {
    return new Promise((resolve, reject) => {
      const sock = new WebSocket(WS_URL);
      sock.binaryType = 'arraybuffer';
      sock.onopen  = () => { log('WS connected to backend'); resolve(sock); };
      sock.onerror = (e) => reject(new Error('WS connection failed'));
      sock.onclose = () => {
        log('WS closed');
        ws = null;
        if (isTranslating) {
          warn('WS closed during streaming — attempting reconnect in 3 s');
          setTimeout(reconnectWS, 3000);
        }
      };
      sock.onmessage = onServerMessage;
      ws = sock;
    });
  }

  function reconnectWS () {
    connectWS().catch(e => warn('Reconnect failed: ' + e.message));
  }

  function sendJSON (obj) {
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }

  function sendChunk (int16Array) {
    if (ws?.readyState !== WebSocket.OPEN) return;
    
    // The processor sends 2-second chunks (32000 samples at 16kHz)
    const duration = int16Array.length / SAMPLE_RATE;
    const startSec = chunkOffset;
    chunkOffset += duration;

    // Protocol: JSON control header → binary PCM → JSON footer
    sendJSON({ type: 'chunk_start', timestamp_offset: startSec, duration: duration });
    ws.send(int16Array.buffer);
    sendJSON({ type: 'chunk_end' });
    log(`Sent chunk ${startSec.toFixed(1)}s → ${chunkOffset.toFixed(1)}s  (${(int16Array.buffer.byteLength / 1024).toFixed(1)} KB)`);
  }

  // ── Server message handler ─────────────────────────────────────────────────
  function onServerMessage (ev) {
    if (typeof ev.data !== 'string') return;
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }

    log(`Server → ${msg.type}`);

    // Relay ALL server messages to the sidepanel via background service worker
    chrome.runtime.sendMessage({ type: 'FROM_BACKEND', payload: msg }).catch(() => {});
  }

  // ── Audio hook ─────────────────────────────────────────────────────────────
  async function hookVideo (vid) {
    videoEl  = vid;

    // AudioContext at target sample rate — Chrome will resample media internally
    audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });

    // Load the AudioWorklet
    const processorUrl = chrome.runtime.getURL('audio-processor.js');
    await audioCtx.audioWorklet.addModule(processorUrl);

    // createMediaElementSource can only be called once per element
    sourceNode = audioCtx.createMediaElementSource(vid);
    sourceNode.connect(audioCtx.destination);   // keep video audio audible

    // Setup AudioWorkletNode
    workletNode = new AudioWorkletNode(audioCtx, 'pcm-processor');
    sourceNode.connect(workletNode);
    workletNode.connect(audioCtx.destination); // must connect to keep alive

    workletNode.port.onmessage = (ev) => {
      if (!isTranslating) return;
      if (ev.data.type === 'pcm') {
        const int16Array = new Int16Array(ev.data.buffer);
        sendChunk(int16Array);
      }
    };

    log(`Audio hooked via AudioWorklet. ctx.sampleRate=${audioCtx.sampleRate}Hz`);
  }

  // ── UI injection ──────────────────────────────────────────────────────────
  function injectButton () {
    if (document.getElementById('sb-translate-btn')) return;

    btn = document.createElement('button');
    btn.id = 'sb-translate-btn';
    Object.assign(btn.style, {
      position     : 'fixed',
      bottom       : '88px',
      right        : '20px',
      zIndex       : '99999',
      padding      : '11px 20px',
      background   : 'linear-gradient(135deg,#7c6dfa,#38bdf8)',
      color        : '#fff',
      border       : 'none',
      borderRadius : '28px',
      fontSize     : '13px',
      fontWeight   : '700',
      fontFamily   : 'Inter,system-ui,sans-serif',
      cursor       : 'pointer',
      boxShadow    : '0 4px 20px rgba(124,109,250,0.55)',
      transition   : 'all 0.2s ease',
      letterSpacing: '0.2px',
      userSelect   : 'none',
    });
    btn.innerHTML = '🤟 Translate to ISL';

    btn.onmouseenter = () => (btn.style.transform = 'translateY(-2px)');
    btn.onmouseleave = () => (btn.style.transform = 'none');
    btn.onclick      = onBtnClick;

    document.body.appendChild(btn);
    log('Translate button injected into YouTube page');
  }

  async function onBtnClick () {
    if (isTranslating) {
      stopAll();
      return;
    }

    const vid = document.querySelector('video');
    if (!vid) { warn('No <video> element on page'); return; }

    setButtonState('connecting');

    try {
      await connectWS();
      
      if (!audioCtx) {
        await hookVideo(vid);
      } else {
        await audioCtx.resume();
      }

      isTranslating = true;
      chunkOffset   = 0;

      setButtonState('recording');
      log('Capture started — streaming audio via AudioWorklet...');
    } catch (err) {
      warn('Start failed: ' + err.message);
      setButtonState('idle');
    }
  }

  function stopAll () {
    isTranslating = false;
    if (ws) { ws.close(); ws = null; }
    if (audioCtx) { audioCtx.suspend(); } // Suspend instead of close to reuse MediaElementSource
    setButtonState('idle');
    log('Translation stopped');
  }

  function setButtonState (s) {
    if (!btn) return;
    const states = {
      idle        : { label: '🤟 Translate to ISL', bg: 'linear-gradient(135deg,#7c6dfa,#38bdf8)' },
      connecting  : { label: '⏳ Connecting…',       bg: 'linear-gradient(135deg,#4b5563,#374151)' },
      recording   : { label: '⏹ Stop Translation',  bg: 'linear-gradient(135deg,#f87171,#c0392b)' },
    };
    const st = states[s] ?? states.idle;
    btn.innerHTML         = st.label;
    btn.style.background  = st.bg;
    btn.style.boxShadow   = s === 'recording'
      ? '0 4px 20px rgba(248,113,113,0.5)'
      : '0 4px 20px rgba(124,109,250,0.55)';
  }

  // ═══════════════════════════════════════════════════════════════════════════
  // CURATED OVERLAY (playback mode) — floating ISL avatar synced to currentTime
  // ═══════════════════════════════════════════════════════════════════════════
  const TARGET_VIDEO_ID = 'GqsaSD_0MKc';   // the curated demo video
  let overlayBox = null, overlayFrame = null, overlayBtn = null;
  let timePumpId = null;

  function currentVideoId () {
    return new URLSearchParams(location.search).get('v');
  }

  function buildOverlay () {
    if (overlayBox) return;
    overlayBox = document.createElement('div');
    overlayBox.id = 'sb-overlay';
    Object.assign(overlayBox.style, {
      position:'fixed', bottom:'90px', right:'20px', width:'300px', height:'400px',
      zIndex:'99998', borderRadius:'14px', overflow:'hidden', resize:'both',
      boxShadow:'0 12px 40px rgba(0,0,0,.5)', background:'transparent',
      minWidth:'200px', minHeight:'260px',
    });

    // Drag handle
    const handle = document.createElement('div');
    Object.assign(handle.style, {
      position:'absolute', top:'0', left:'0', right:'0', height:'26px', zIndex:'5',
      cursor:'move', background:'linear-gradient(180deg,rgba(124,109,250,.0),rgba(0,0,0,0))',
    });
    handle.title = 'Drag to move';

    overlayFrame = document.createElement('iframe');
    overlayFrame.src = chrome.runtime.getURL('overlay.html') + '?overlay=1';
    Object.assign(overlayFrame.style, {
      width:'100%', height:'100%', border:'none', background:'transparent',
    });
    overlayFrame.allowTransparency = 'true';

    overlayBox.appendChild(overlayFrame);
    overlayBox.appendChild(handle);
    document.body.appendChild(overlayBox);
    makeDraggable(overlayBox, handle);
    log('ISL overlay injected');
  }

  function makeDraggable (box, handle) {
    let sx = 0, sy = 0, ox = 0, oy = 0, dragging = false;
    handle.addEventListener('mousedown', (e) => {
      dragging = true; sx = e.clientX; sy = e.clientY;
      const r = box.getBoundingClientRect(); ox = r.left; oy = r.top;
      e.preventDefault();
    });
    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      box.style.left = (ox + e.clientX - sx) + 'px';
      box.style.top  = (oy + e.clientY - sy) + 'px';
      box.style.right = 'auto'; box.style.bottom = 'auto';
    });
    window.addEventListener('mouseup', () => { dragging = false; });
  }

  function startTimePump () {
    const vid = document.querySelector('video');
    if (!vid) return;
    const pump = () => {
      if (overlayFrame?.contentWindow) {
        overlayFrame.contentWindow.postMessage(
          { type:'SB_VIDEO_TIME', t: vid.currentTime, playing: !vid.paused }, '*');
      }
      timePumpId = requestAnimationFrame(pump);
    };
    cancelAnimationFrame(timePumpId);
    timePumpId = requestAnimationFrame(pump);
  }

  function stopTimePump () { cancelAnimationFrame(timePumpId); timePumpId = null; }

  function toggleOverlay () {
    if (overlayBox) {
      overlayBox.remove(); overlayBox = overlayFrame = null;
      stopTimePump();
      setOverlayBtn(false);
    } else {
      buildOverlay();
      startTimePump();
      setOverlayBtn(true);
    }
  }

  function setOverlayBtn (on) {
    if (!overlayBtn) return;
    overlayBtn.innerHTML = on ? '✖ Hide ISL Avatar' : '🎬 Show ISL Avatar';
    overlayBtn.style.background = on
      ? 'linear-gradient(135deg,#f87171,#c0392b)'
      : 'linear-gradient(135deg,#10b981,#059669)';
  }

  function injectOverlayButton () {
    if (document.getElementById('sb-overlay-btn')) return;
    overlayBtn = document.createElement('button');
    overlayBtn.id = 'sb-overlay-btn';
    Object.assign(overlayBtn.style, {
      position:'fixed', bottom:'140px', right:'20px', zIndex:'99999',
      padding:'11px 20px', color:'#fff', border:'none', borderRadius:'28px',
      fontSize:'13px', fontWeight:'700', fontFamily:'Inter,system-ui,sans-serif',
      cursor:'pointer', boxShadow:'0 4px 20px rgba(16,185,129,.5)', userSelect:'none',
    });
    setOverlayBtn(false);
    overlayBtn.onclick = toggleOverlay;
    document.body.appendChild(overlayBtn);

    // Auto-open on the curated demo video so the demo "just works".
    if (currentVideoId() === TARGET_VIDEO_ID) toggleOverlay();
  }

  // ── Boot: wait for YouTube SPA to render video ────────────────────────────
  function tryInject () {
    if (document.querySelector('video')) {
      // injectButton();  // (old live-translate button — disabled; overlay is the demo)
      injectOverlayButton();
    } else {
      // Watch for video appearing (YouTube is a SPA)
      const obs = new MutationObserver(() => {
        if (document.querySelector('video')) { obs.disconnect(); injectButton(); }
      });
      obs.observe(document.body, { childList: true, subtree: true });
    }
  }

  // Re-inject on YouTube SPA navigation (URL changes without full page reload)
  let _lastHref = location.href;
  const _navObs = new MutationObserver(() => {
    if (location.href !== _lastHref) {
      _lastHref = location.href;
      if (_lastHref.includes('/watch')) setTimeout(tryInject, 1500);
    }
  });
  _navObs.observe(document.querySelector('title') || document.documentElement,
    { childList: true, subtree: true });

  tryInject();
})();
