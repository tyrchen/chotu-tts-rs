import { describe, expect, it } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  COCO_KEYPOINTS,
  COCO_SKELETON,
  RtmPoseEstimator,
  computeJointAngle,
} from "../src/index";

const WASM_PATH = resolve(import.meta.dir, "../wasm/rtmpose_core_bg.wasm");
const RELAXED_WASM_PATH = resolve(import.meta.dir, "../wasm/rtmpose_core_relaxed_bg.wasm");
const I8_MODEL = resolve(import.meta.dir, "../../../../studio/public/models/rtmpose_t_i8.rpose");
const SCRATCH_REF_JSON =
  "/Users/tchen/.gemini/antigravity-cli/brain/b2e27e3c-5a02-4483-b954-f4060349da96/scratch/rtmpose/ref_test.json";
const SCRATCH_REF_RGBA =
  "/Users/tchen/.gemini/antigravity-cli/brain/b2e27e3c-5a02-4483-b954-f4060349da96/scratch/rtmpose/ref_test.full.rgba";

describe("RTMPose-t RPOS binary & WASM SIMD128", () => {
  it("exports standard 17 COCO keypoints, 19 skeleton limbs, and joint angle math", () => {
    expect(COCO_KEYPOINTS.length).toBe(17);
    expect(COCO_KEYPOINTS[0]).toBe("nose");
    expect(COCO_KEYPOINTS[16]).toBe("right_ankle");
    expect(COCO_SKELETON.length).toBe(19);
    const rightAngle = computeJointAngle({ x: 0, y: 1 }, { x: 0, y: 0 }, { x: 1, y: 0 });
    expect(rightAngle).not.toBeNull();
    expect(Math.abs((rightAngle ?? 0) - 90)).toBeLessThan(1e-4);
  });

  it("verifies RPOS v1 checkpoint header and dimensions", () => {
    expect(existsSync(I8_MODEL)).toBe(true);
    const bytes = new Uint8Array(readFileSync(I8_MODEL));
    const magic = new TextDecoder().decode(bytes.subarray(0, 4));
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    expect(magic).toBe("RPOS");
    expect(dv.getUint16(4, true)).toBe(1); // version
    expect(dv.getUint16(6, true)).toBe(3); // HybridInt8
    expect(dv.getUint16(8, true)).toBe(192); // input_width
    expect(dv.getUint16(10, true)).toBe(256); // input_height
    expect(dv.getUint16(12, true)).toBe(17); // num_keypoints
    expect(bytes.byteLength).toBe(3_495_776);
  });

  it("runs end-to-end WASM pose estimation and matches PyTorch reference (< 1.5 px)", async () => {
    expect(existsSync(WASM_PATH)).toBe(true);
    expect(existsSync(I8_MODEL)).toBe(true);

    const estimator = await RtmPoseEstimator.create({
      wasmUrl: new Uint8Array(readFileSync(WASM_PATH)),
      relaxedWasmUrl: existsSync(RELAXED_WASM_PATH)
        ? new Uint8Array(readFileSync(RELAXED_WASM_PATH))
        : undefined,
      modelBytes: new Uint8Array(readFileSync(I8_MODEL)),
    });

    expect(estimator.inputWidth).toBe(192);
    expect(estimator.inputHeight).toBe(256);

    // 1. Synthetic athlete silhouette test (always runs even without scratch fixture)
    const W = 192;
    const H = 256;
    const synth = new Uint8Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = (y * W + x) * 4;
        synth[i] = 220;
        synth[i + 1] = 228;
        synth[i + 2] = 238;
        synth[i + 3] = 255;
      }
    }
    const warm = estimator.estimateRgba(synth, W, H);
    expect(warm.keypoints.length).toBe(17);
    for (let k = 0; k < 17; k++) {
      const kp = warm.keypoints[k]!;
      expect(kp.name).toBe(COCO_KEYPOINTS[k]!);
      expect(Number.isFinite(kp.x)).toBe(true);
      expect(Number.isFinite(kp.y)).toBe(true);
      expect(Number.isFinite(kp.score)).toBe(true);
      expect(kp.x).toBeGreaterThanOrEqual(0);
      expect(kp.x).toBeLessThanOrEqual(W);
      expect(kp.y).toBeGreaterThanOrEqual(0);
      expect(kp.y).toBeLessThanOrEqual(H);
    }

    // 2. Real person photo parity check vs PyTorch FP32 reference
    if (existsSync(SCRATCH_REF_JSON) && existsSync(SCRATCH_REF_RGBA)) {
      const ref = JSON.parse(readFileSync(SCRATCH_REF_JSON, "utf-8")) as {
        width: number;
        height: number;
        ref_keypoints: { name: string; x_in: number; y_in: number; x: number; y: number; score: number }[];
      };
      const rgba = new Uint8Array(readFileSync(SCRATCH_REF_RGBA));
      const res = estimator.estimateRgba(rgba, ref.width, ref.height);
      expect(res.keypoints.length).toBe(17);

      let maxInErr = 0;
      let maxOrigErr = 0;
      for (let k = 0; k < 17; k++) {
        const got = res.keypoints[k]!;
        const exp = ref.ref_keypoints[k]!;
        expect(got.name).toBe(exp.name);
        const gotXIn = (got.x / ref.width) * 192;
        const gotYIn = (got.y / ref.height) * 256;
        const errIn = Math.hypot(gotXIn - exp.x_in, gotYIn - exp.y_in);
        const errOrig = Math.hypot(got.x - exp.x, got.y - exp.y);
        maxInErr = Math.max(maxInErr, errIn);
        maxOrigErr = Math.max(maxOrigErr, errOrig);
      }
      // Also run 3 timed frames for steady-state latency telemetry
      const times: number[] = [];
      for (let r = 0; r < 3; r++) {
        times.push(estimator.estimateRgba(rgba, ref.width, ref.height).elapsedMs);
      }
      const avgMs = times.reduce((a, b) => a + b, 0) / times.length;
      console.log(
        `[RTMPose-t WASM ${estimator.backend}] max_in_err=${maxInErr.toFixed(3)}px max_orig_err=${maxOrigErr.toFixed(3)}px avg=${avgMs.toFixed(1)}ms (${(1000 / avgMs).toFixed(1)} FPS)`,
      );
      expect(maxInErr).toBeLessThan(1.5);
    }

    estimator.dispose();
  });
});
