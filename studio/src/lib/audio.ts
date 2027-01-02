/** Shared browser audio & WebAssembly capability helpers used across Studio plugins. */

import { useCallback, useEffect, useRef, useState } from "react";

const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03,
  0x02, 0x01, 0x00, 0x0a, 0x16, 0x01, 0x14, 0x00, 0xfd, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
]);

// Minimal module exercising `f32x4.relaxed_madd` (0xfd 0x05 0x02)
const WASM_RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x01, 0x60, 0x03, 0x7b, 0x7b, 0x7b,
  0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x0d, 0x01, 0x0b, 0x00, 0x20, 0x00, 0x20, 0x01, 0x20,
  0x02, 0xfd, 0x85, 0x02, 0x0b,
]);

export interface BrowserCapabilities {
  wasm: boolean;
  simd128: boolean;
  relaxedSimd: boolean;
  workers: boolean;
  audioContext: boolean;
  decompressionStream: boolean;
  crossOriginIsolated: boolean;
  cores: number;
}

export function getAudioContextCtor(): typeof AudioContext {
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
  );
}

export function probeBrowserCapabilities(): BrowserCapabilities {
  const wasm = typeof WebAssembly !== "undefined";
  let simd128 = false;
  let relaxedSimd = false;
  if (wasm) {
    try {
      simd128 = WebAssembly.validate(WASM_SIMD_PROBE);
    } catch {}
    try {
      relaxedSimd = WebAssembly.validate(WASM_RELAXED_SIMD_PROBE);
    } catch {}
  }
  return {
    wasm,
    simd128,
    relaxedSimd,
    workers: typeof Worker !== "undefined",
    audioContext:
      typeof AudioContext !== "undefined" ||
      typeof (window as unknown as { webkitAudioContext?: unknown }).webkitAudioContext !==
        "undefined",
    decompressionStream: typeof DecompressionStream !== "undefined",
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
    cores: navigator.hardwareConcurrency || 1,
  };
}

export function concatFloat32(chunks: Float32Array[]): Float32Array {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

export function normalizeHeadroom(pcm: Float32Array, ceiling = 0.94): Float32Array {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]!);
    if (a > peak) peak = a;
  }
  if (peak <= ceiling || peak === 0) return pcm;
  const scale = ceiling / peak;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i]! * scale;
  return out;
}

export function computeRms(pcm: Float32Array): number {
  if (pcm.length === 0) return 0;
  let s2 = 0;
  for (let i = 0; i < pcm.length; i++) s2 += pcm[i]! * pcm[i]!;
  return Math.sqrt(s2 / pcm.length);
}

/** Computes Signal-to-Noise Ratio in dB between a reference waveform and an estimate. */
export function computeSnrDb(reference: Float32Array, estimate: Float32Array): number {
  const n = Math.min(reference.length, estimate.length);
  if (n === 0) return 0;
  let sig = 0;
  let err = 0;
  for (let i = 0; i < n; i++) {
    const r = reference[i]!;
    const d = estimate[i]! - r;
    sig += r * r;
    err += d * d;
  }
  return 10 * Math.log10((sig + 1e-12) / (err + 1e-12));
}

/** Mixes deterministic broadband white noise into `clean` at the target SNR (dB). */
export function mixWhiteNoise(
  clean: Float32Array,
  snrDb: number,
  seedInit = 0x7e571234,
): Float32Array {
  let seed = seedInit >>> 0;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  const cleanRms = Math.max(computeRms(clean), 1e-4);
  const noiseRms = cleanRms / Math.pow(10, snrDb / 20);
  const scale = noiseRms * Math.sqrt(3);
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    out[i] = Math.max(-0.98, Math.min(0.98, (clean[i] ?? 0) + nextRand() * scale));
  }
  return out;
}

export function encodeWav(pcm: Float32Array, sampleRate: number): Blob {
  const safe = normalizeHeadroom(pcm, 0.96);
  const numSamples = safe.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  let off = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, safe[i]!));
    view.setInt16(off, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

/** Alias for 16-bit PCM mono WAV encoding. */
export const encodeWav16 = encodeWav;

/** Encodes mono PCM to 16-bit WAV and triggers a clean browser download (revoking object URL). */
export function downloadWav(pcm: Float32Array, sampleRate: number, filename: string): void {
  const blob = encodeWav(pcm, sampleRate);
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** Resamples mono PCM from `inputSampleRate` to `targetSampleRate` using windowed sinc / linear interpolation. */
export function resamplePcm(
  pcm: Float32Array,
  inputSampleRate: number,
  targetSampleRate: number,
): Float32Array {
  if (pcm.length === 0) return new Float32Array(0);
  if (Math.round(inputSampleRate) === targetSampleRate) return new Float32Array(pcm);

  const ratio = inputSampleRate / targetSampleRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);

  if (ratio > 1.0) {
    const cutoff = 1.0 / ratio;
    const halfWidth = Math.min(8, Math.max(2, Math.ceil(2.0 * ratio)));
    for (let i = 0; i < outLen; i++) {
      const center = (i + 0.5) * ratio - 0.5;
      const j0 = Math.max(0, Math.floor(center) - halfWidth);
      const j1 = Math.min(pcm.length - 1, Math.ceil(center) + halfWidth);
      let acc = 0;
      let wSum = 0;
      for (let j = j0; j <= j1; j++) {
        const d = j - center;
        const x = Math.PI * d * cutoff;
        const sinc = Math.abs(x) < 1e-6 ? 1.0 : Math.sin(x) / x;
        const win = 0.5 + 0.5 * Math.cos((Math.PI * d) / (halfWidth + 1));
        const w = sinc * win;
        acc += pcm[j]! * w;
        wSum += w;
      }
      out[i] = wSum > 1e-9 ? acc / wSum : 0;
    }
  } else {
    const lastIdx = pcm.length - 1;
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const i0 = Math.min(lastIdx, Math.floor(pos));
      const i1 = Math.min(lastIdx, i0 + 1);
      const frac = pos - i0;
      out[i] = pcm[i0]! * (1.0 - frac) + pcm[i1]! * frac;
    }
  }
  return out;
}

export function resampleTo16k(pcm: Float32Array, inputSampleRate: number): Float32Array {
  return resamplePcm(pcm, inputSampleRate, 16000);
}

export function trimSilence(pcm: Float32Array, sampleRate = 16000, padMs = 180): Float32Array {
  if (pcm.length === 0) return pcm;
  const frameLen = Math.max(1, Math.round(sampleRate * 0.02));
  let maxRms = 0;
  const rmsList: number[] = [];
  for (let i = 0; i < pcm.length; i += frameLen) {
    const end = Math.min(pcm.length, i + frameLen);
    let s2 = 0;
    for (let j = i; j < end; j++) s2 += pcm[j]! * pcm[j]!;
    const r = Math.sqrt(s2 / Math.max(1, end - i));
    rmsList.push(r);
    if (r > maxRms) maxRms = r;
  }
  const thresh = Math.max(maxRms * 0.08, 0.0025);
  let first = -1;
  let last = -1;
  for (let k = 0; k < rmsList.length; k++) {
    if (rmsList[k]! >= thresh) {
      if (first === -1) first = k;
      last = k;
    }
  }
  if (first === -1) return pcm;
  const padSamples = Math.round((sampleRate * padMs) / 1000);
  const start = Math.max(0, first * frameLen - padSamples);
  const end = Math.min(pcm.length, (last + 1) * frameLen + padSamples);
  return pcm.slice(start, end);
}

/** Decodes any browser-supported audio file/blob to mono PCM at the requested target sample rate. */
export async function decodeAudioToSampleRate(
  arrayBuffer: ArrayBuffer,
  targetSampleRate: number,
): Promise<{ pcm: Float32Array; durationSec: number }> {
  const Ctx = getAudioContextCtor();
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const channels = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let c = 0; c < channels; c++) {
      const data = decoded.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] = (mono[i] ?? 0) + data[i]! / channels;
    }
    const pcm = resamplePcm(mono, decoded.sampleRate, targetSampleRate);
    return { pcm, durationSec: pcm.length / targetSampleRate };
  } finally {
    await ctx.close();
  }
}

export async function decodeAudioBlobTo16k(
  arrayBuffer: ArrayBuffer,
): Promise<{ pcm16k: Float32Array; durationSec: number }> {
  const { pcm, durationSec } = await decodeAudioToSampleRate(arrayBuffer, 16000);
  return { pcm16k: pcm, durationSec };
}

/** Alias for decoding audio bytes to 16 kHz mono Float32 PCM. */
export const decodeAudioToPcm16k = decodeAudioBlobTo16k;

export interface PlayPcmOptions {
  /** Existing AudioContext to reuse (created automatically if omitted). */
  ctx?: AudioContext | null;
  /** Whether to apply headroom normalization before playback (default: false). */
  normalize?: boolean;
  /** Callback invoked when playback ends naturally. */
  onEnded?: () => void;
}

export interface PlayPcmHandle {
  ctx: AudioContext;
  node: AudioBufferSourceNode;
  stop: () => void;
}

/** Plays a mono Float32 PCM buffer through Web Audio API and returns a stoppable handle. */
export function playPcm(
  pcm: Float32Array,
  sampleRate: number,
  options: PlayPcmOptions = {},
): PlayPcmHandle {
  const Ctx = getAudioContextCtor();
  const ctx = options.ctx ?? new Ctx();
  if (ctx.state === "suspended") {
    void ctx.resume();
  }
  const samples = options.normalize ? normalizeHeadroom(pcm, 0.94) : pcm;
  const buf = ctx.createBuffer(1, samples.length, sampleRate);
  buf.getChannelData(0).set(samples);
  const node = ctx.createBufferSource();
  node.buffer = buf;
  node.connect(ctx.destination);
  if (options.onEnded) {
    node.onended = options.onEnded;
  }
  node.start();
  return {
    ctx,
    node,
    stop: () => {
      try {
        node.stop();
      } catch {
        // already stopped
      }
    },
  };
}

/** React hook managing single-active-track PCM playback with automatic AudioContext cleanup. */
export function useAudioPlayback<TTrack extends string = string>() {
  const [playingTrack, setPlayingTrack] = useState<TTrack | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const nodeRef = useRef<AudioBufferSourceNode | null>(null);
  const trackRef = useRef<TTrack | null>(null);

  const stop = useCallback(() => {
    try {
      nodeRef.current?.stop();
    } catch {
      // ignore if already stopped
    }
    nodeRef.current = null;
    trackRef.current = null;
    setPlayingTrack(null);
  }, []);

  const play = useCallback(
    (
      pcm: Float32Array | null | undefined,
      sampleRate: number,
      track: TTrack,
      options?: { normalize?: boolean; toggle?: boolean },
    ) => {
      if (!pcm || pcm.length === 0) return;
      if ((options?.toggle ?? true) && trackRef.current === track) {
        stop();
        return;
      }
      stop();
      const handle = playPcm(pcm, sampleRate, {
        ctx: ctxRef.current,
        normalize: options?.normalize,
        onEnded: () => {
          if (nodeRef.current === handle.node) {
            nodeRef.current = null;
            trackRef.current = null;
            setPlayingTrack(null);
          }
        },
      });
      ctxRef.current = handle.ctx;
      nodeRef.current = handle.node;
      trackRef.current = track;
      setPlayingTrack(track);
    },
    [stop],
  );

  useEffect(() => {
    return () => {
      try {
        nodeRef.current?.stop();
      } catch {
        // ignore
      }
      nodeRef.current = null;
      void ctxRef.current?.close();
      ctxRef.current = null;
    };
  }, []);

  return { playingTrack, play, stop };
}
