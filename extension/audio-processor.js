/**
 * audio-processor.js — AudioWorklet Processor
 * Runs in a dedicated audio thread. Converts Float32 samples → Int16 PCM
 * and accumulates them into 2-second chunks before posting to the main thread.
 */

const SAMPLE_RATE    = 16000;
const CHUNK_SECONDS  = 0.25;   // small frames → continuous streaming to Deepgram (low latency)
const CHUNK_SAMPLES  = SAMPLE_RATE * CHUNK_SECONDS; // 4 000 Int16 samples (~250 ms)

class PCMProcessor extends AudioWorkletProcessor {
  constructor () {
    super();
    this._buf = [];   // accumulation buffer (numbers → sent as Int16Array)
  }

  process (inputs) {
    const channel = inputs[0]?.[0];          // mono channel, Float32Array
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      // Clamp to [-1, 1] then scale to Int16 range
      const s = Math.max(-1, Math.min(1, channel[i]));
      this._buf.push(s < 0 ? s * 32768 : s * 32767);
    }

    // Fire once we have a full 2-second chunk
    if (this._buf.length >= CHUNK_SAMPLES) {
      const int16 = new Int16Array(this._buf.splice(0, CHUNK_SAMPLES));
      // Transfer the underlying ArrayBuffer (zero-copy)
      this.port.postMessage({ type: 'pcm', buffer: int16.buffer }, [int16.buffer]);
    }

    return true;  // keep processor alive
  }
}

registerProcessor('pcm-processor', PCMProcessor);
