# tensa-zoo-rt-web

[Live Studio](https://tyrchen.github.io/tensa-zoo/) · [GitHub](https://github.com/tyrchen/tensa-zoo)

**Zero-dependency browser accelerator runtime for `tensa-zoo` pure-Rust WebAssembly & WebGPU SDKs**:

- Live hardware capability probes (`detectCapabilities()`, `isSimdEnabled()`, `isRelaxedSimdEnabled()`, `probeWebGpu()`, `selectWasmVariant()`).
- Resilient Cache API + Hugging Face Hub CDN checkpoint fetcher (`fetchModelBytes()`, `streamModelChunks()`).
- Streaming chunked WASM model loader (`loadChunkedWasmModel()`, `initZooWasmStreaming()`) for `> 25 MiB` checkpoints without JS->WASM double-copy spikes.
- Lean WGSL WebGPU compute runners (`WebGpuRunner`, `WebGpuModnetEngine`, `WebGpuRealEsrganEngine`).
- Worker pool & overlapping image tile executor (`WasmWorkerPool`, `ShardedWasmExecutor`, `runTiledRgba()`).

## Install

```bash
npm install tensa-zoo-rt-web
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`) — see `LICENSE` and `NOTICE`.
