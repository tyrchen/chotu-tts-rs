/** Shared Vision image, canvas, RGBA extraction, PNG download, and webcam helpers. */

import { useCallback, useEffect, useRef, useState } from "react";

export interface FitDimensionsOptions {
  /** Maximum width/height dimension (maintains aspect ratio). */
  maxDim?: number;
  /** Snap output dimensions to a multiple of this value (e.g. `14` for ViT patch grids). */
  multipleOf?: number;
  /** Minimum output dimension after scaling (default: `1`). */
  minDim?: number;
  /** When `true` and `maxDim` is set, forces a square `maxDim × maxDim` center-crop target. */
  squareCrop?: boolean;
}

export interface CanvasRgbaResult {
  rgba: Uint8Array;
  clamped: Uint8ClampedArray;
  width: number;
  height: number;
}

/** Computes target canvas dimensions preserving aspect ratio, optional maxDim, and optional grid alignment. */
export function fitDimensions(
  srcW: number,
  srcH: number,
  options: FitDimensionsOptions = {},
): { width: number; height: number } {
  const safeW = Math.max(1, Math.round(srcW));
  const safeH = Math.max(1, Math.round(srcH));
  const { maxDim, multipleOf, minDim = 1, squareCrop = false } = options;

  if (squareCrop && maxDim) {
    const side = Math.max(minDim, Math.round(maxDim));
    return { width: side, height: side };
  }

  let scale = 1;
  if (maxDim && maxDim > 0) {
    const longest = Math.max(safeW, safeH);
    scale = multipleOf ? maxDim / longest : Math.min(1, maxDim / longest);
  }

  let width = Math.round(safeW * scale);
  let height = Math.round(safeH * scale);

  if (multipleOf && multipleOf > 1) {
    width = Math.round(width / multipleOf) * multipleOf;
    height = Math.round(height / multipleOf) * multipleOf;
  }

  return {
    width: Math.max(minDim, width),
    height: Math.max(minDim, height),
  };
}

/** Draws an HTMLImageElement / Video / Canvas into RGBA bytes, supporting optional resize and center-crop. */
export function imageToRgba(
  img: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  maxDim?: number,
  options?: Omit<FitDimensionsOptions, "maxDim">,
): { imageData: ImageData; rgba: Uint8Array; width: number; height: number } {
  const srcW =
    img instanceof HTMLVideoElement
      ? img.videoWidth || 640
      : img instanceof HTMLImageElement
        ? img.naturalWidth || img.width
        : img.width;
  const srcH =
    img instanceof HTMLVideoElement
      ? img.videoHeight || 480
      : img instanceof HTMLImageElement
        ? img.naturalHeight || img.height
        : img.height;

  const { width, height } = fitDimensions(srcW, srcH, { ...options, maxDim });
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D canvas context unavailable");
  }

  if (options?.squareCrop) {
    const side = Math.min(srcW, srcH);
    const sx = Math.floor((srcW - side) / 2);
    const sy = Math.floor((srcH - side) / 2);
    ctx.drawImage(img, sx, sy, side, side, 0, 0, width, height);
  } else {
    ctx.drawImage(img, 0, 0, width, height);
  }

  const imageData = ctx.getImageData(0, 0, width, height);
  const rgba = new Uint8Array(
    imageData.data.buffer,
    imageData.data.byteOffset,
    imageData.data.byteLength,
  );
  return { imageData, rgba, width, height };
}

/** Loads an uploaded `File` into an `HTMLImageElement`, guaranteeing `URL.revokeObjectURL` cleanup. */
export function loadImageFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Failed to decode image "${file.name}"`));
    };
    img.src = url;
  });
}

/** Decodes an uploaded image `File` to `ImageData` and `Uint8Array` RGBA with guaranteed object URL cleanup. */
export async function fileToImageData(
  file: File,
  options: FitDimensionsOptions = {},
): Promise<{ imageData: ImageData; rgba: Uint8Array; width: number; height: number }> {
  const img = await loadImageFile(file);
  return imageToRgba(img, options.maxDim, options);
}

/** Draws an uploaded image `File` directly onto `canvas` with clean `URL.revokeObjectURL` and returns its RGBA view. */
export async function drawFileToCanvas(
  file: File,
  canvas: HTMLCanvasElement,
  options: FitDimensionsOptions = {},
): Promise<CanvasRgbaResult> {
  const img = await loadImageFile(file);
  const srcW = img.naturalWidth || img.width;
  const srcH = img.naturalHeight || img.height;
  const { width, height } = fitDimensions(srcW, srcH, options);
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D canvas context unavailable");
  }
  if (options.squareCrop) {
    const side = Math.min(srcW, srcH);
    const sx = Math.floor((srcW - side) / 2);
    const sy = Math.floor((srcH - side) / 2);
    ctx.drawImage(img, sx, sy, side, side, 0, 0, width, height);
  } else {
    ctx.drawImage(img, 0, 0, width, height);
  }
  const imgData = ctx.getImageData(0, 0, width, height);
  return {
    rgba: new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, imgData.data.byteLength),
    clamped: imgData.data,
    width,
    height,
  };
}

/** Extracts an RGBA `Uint8Array` view from an existing 2D canvas without copying pixel bytes. */
export function readCanvasRgba(
  canvas: HTMLCanvasElement | null,
  width?: number,
  height?: number,
): CanvasRgbaResult | null {
  if (!canvas) return null;
  const w = width ?? canvas.width;
  const h = height ?? canvas.height;
  if (w <= 0 || h <= 0) return null;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const imgData = ctx.getImageData(0, 0, w, h);
  return {
    rgba: new Uint8Array(imgData.data.buffer, imgData.data.byteOffset, imgData.data.byteLength),
    clamped: imgData.data,
    width: w,
    height: h,
  };
}

/** Writes an RGBA pixel buffer onto a canvas, resizing the canvas to `width × height`. */
export function drawRgbaToCanvas(
  canvas: HTMLCanvasElement | null,
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): boolean {
  if (!canvas || width <= 0 || height <= 0) return false;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  const img = ctx.createImageData(width, height);
  img.data.set(rgba);
  ctx.putImageData(img, 0, 0);
  return true;
}

/** Downloads a `<canvas>` snapshot as a PNG file. */
export function canvasToPngDownload(canvas: HTMLCanvasElement | null, filename: string): boolean {
  if (!canvas || canvas.width === 0 || canvas.height === 0) return false;
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = filename;
  a.click();
  return true;
}

export interface UseWebcamLoopOptions {
  /** Preferred camera facing mode (`"user"` or `"environment"`). */
  facingMode?: "user" | "environment";
  /** Ideal capture resolution (default: `640×480`). */
  idealWidth?: number;
  idealHeight?: number;
  /** Called on each `requestAnimationFrame` while video is ready. */
  onFrame: (video: HTMLVideoElement, width: number, height: number) => void;
}

/** React hook managing live webcam video streaming + RAF loop with guaranteed track cleanup on unmount. */
export function useWebcamLoop(options: UseWebcamLoopOptions) {
  const [isCamOn, setIsCamOn] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const stop = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    streamRef.current?.getTracks().forEach((tr) => tr.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCamOn(false);
  }, []);

  const toggle = useCallback(async () => {
    if (streamRef.current) {
      stop();
      return;
    }
    const opts = optionsRef.current;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: opts.idealWidth ?? 640 },
        height: { ideal: opts.idealHeight ?? 480 },
        facingMode: opts.facingMode ?? "user",
      },
      audio: false,
    });
    streamRef.current = stream;
    const video = videoRef.current;
    if (!video) {
      stop();
      return;
    }
    video.srcObject = stream;
    await video.play();
    setIsCamOn(true);

    const loop = () => {
      if (!streamRef.current) return;
      if (video.readyState >= 2) {
        const w = video.videoWidth || opts.idealWidth || 640;
        const h = video.videoHeight || opts.idealHeight || 480;
        optionsRef.current.onFrame(video, w, h);
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
  }, [stop]);

  useEffect(() => stop, [stop]);

  return { isCamOn, videoRef, toggle, stop };
}
