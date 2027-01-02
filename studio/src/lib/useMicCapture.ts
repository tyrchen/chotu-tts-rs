/** Universal React hook for microphone capture, resampling, streaming chunks, and clean teardown. */

import { useCallback, useEffect, useRef, useState } from "react";
import { concatFloat32, getAudioContextCtor, resamplePcm } from "./audio";

export interface UseMicCaptureOptions {
  /**
   * Target output sample rate in Hz (default: `16000`).
   * Set to `24000` for 24 kHz codecs (e.g. SNAC), or `0` to keep the native AudioContext sample rate.
   */
  targetSampleRate?: number;
  /** ScriptProcessorNode buffer size (default: `2048`). */
  bufferSize?: 1024 | 2048 | 4096;
  /** Audio constraints passed to `getUserMedia`. */
  audioConstraints?: MediaTrackConstraints | boolean;
  /** Optional automatic stop duration in seconds (updates `elapsedSec` every 100 ms). */
  maxDurationSec?: number;
  /** Whether to buffer captured PCM chunks so `stop()` / `onComplete` receive the full recording. */
  recordBuffer?: boolean;
  /** Streaming callback invoked on every audio frame (resampled to `targetSampleRate`). */
  onChunk?: (chunk: Float32Array, sampleRate: number) => void;
  /** Callback invoked when recording stops with `emitComplete !== false` and buffered samples exist. */
  onComplete?: (pcm: Float32Array, sampleRate: number) => void;
  /** Callback invoked if microphone permission or AudioContext initialization fails. */
  onError?: (err: Error) => void;
}

export interface UseMicCaptureResult {
  isRecording: boolean;
  elapsedSec: number;
  error: string | null;
  start: () => Promise<boolean>;
  stop: (options?: { emitComplete?: boolean }) => Float32Array;
  toggle: () => Promise<void>;
}

const DEFAULT_AUDIO_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: false,
  autoGainControl: true,
};

/**
 * Consolidates `navigator.mediaDevices.getUserMedia`, `AudioContext` resampling,
 * `ScriptProcessorNode` streaming (`onChunk`), optional timed buffered recording,
 * and automatic MediaStreamTrack + AudioContext teardown on unmount.
 */
export function useMicCapture(options: UseMicCaptureOptions = {}): UseMicCaptureResult {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const optionsRef = useRef(options);
  optionsRef.current = options;

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const srcRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const activeRateRef = useRef<number>(options.targetSampleRate ?? 16000);
  const isRecordingRef = useRef(false);

  const stop = useCallback((stopOpts?: { emitComplete?: boolean }): Float32Array => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (procRef.current) {
      procRef.current.onaudioprocess = null;
      try {
        procRef.current.disconnect();
      } catch {
        // ignore
      }
      procRef.current = null;
    }
    if (srcRef.current) {
      try {
        srcRef.current.disconnect();
      } catch {
        // ignore
      }
      srcRef.current = null;
    }
    streamRef.current?.getTracks().forEach((tr) => tr.stop());
    streamRef.current = null;
    void ctxRef.current?.close();
    ctxRef.current = null;

    isRecordingRef.current = false;
    setIsRecording(false);
    setElapsedSec(0);

    const emitComplete = stopOpts?.emitComplete ?? true;
    const chunks = chunksRef.current;
    chunksRef.current = [];
    const joined = chunks.length > 0 ? concatFloat32(chunks) : new Float32Array(0);
    if (emitComplete && joined.length > 0) {
      optionsRef.current.onComplete?.(joined, activeRateRef.current);
    }
    return joined;
  }, []);

  const start = useCallback(async (): Promise<boolean> => {
    if (isRecordingRef.current) return true;
    setError(null);
    const opts = optionsRef.current;
    const targetRate = opts.targetSampleRate ?? 16000;
    const bufferSize = opts.bufferSize ?? 2048;
    const constraints = opts.audioConstraints ?? DEFAULT_AUDIO_CONSTRAINTS;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: constraints });
      const Ctx = getAudioContextCtor();
      const ctx = new Ctx();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(bufferSize, 1, 1);

      const effectiveRate = targetRate > 0 ? targetRate : ctx.sampleRate;
      activeRateRef.current = effectiveRate;
      chunksRef.current = [];

      proc.onaudioprocess = (ev) => {
        const raw = ev.inputBuffer.getChannelData(0);
        const out =
          targetRate > 0
            ? resamplePcm(raw, ctx.sampleRate, targetRate)
            : new Float32Array(raw);
        if (optionsRef.current.recordBuffer) {
          chunksRef.current.push(out);
        }
        optionsRef.current.onChunk?.(out, effectiveRate);
      };

      src.connect(proc);
      proc.connect(ctx.destination);

      streamRef.current = stream;
      ctxRef.current = ctx;
      srcRef.current = src;
      procRef.current = proc;
      isRecordingRef.current = true;
      setIsRecording(true);
      setElapsedSec(0);

      if (opts.maxDurationSec && opts.maxDurationSec > 0) {
        const startedAt = performance.now();
        const maxSec = opts.maxDurationSec;
        timerRef.current = setInterval(() => {
          const s = (performance.now() - startedAt) / 1000;
          setElapsedSec(s);
          if (s >= maxSec) {
            stop({ emitComplete: true });
          }
        }, 100);
      }

      return true;
    } catch (err) {
      const normalized = err instanceof Error ? err : new Error(String(err));
      setError(normalized.message);
      optionsRef.current.onError?.(normalized);
      stop({ emitComplete: false });
      return false;
    }
  }, [stop]);

  const toggle = useCallback(async () => {
    if (isRecordingRef.current) {
      stop({ emitComplete: true });
    } else {
      await start();
    }
  }, [start, stop]);

  useEffect(() => {
    return () => {
      stop({ emitComplete: false });
    };
  }, [stop]);

  return {
    isRecording,
    elapsedSec,
    error,
    start,
    stop,
    toggle,
  };
}
