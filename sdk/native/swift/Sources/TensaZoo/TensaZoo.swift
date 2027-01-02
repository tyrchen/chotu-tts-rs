import CTensaZoo
import Foundation

/// Errors bridged from `libtensa_zoo_ffi` status codes and `tz_last_error()`.
public enum TensaZooError: Error, LocalizedError, Equatable, Sendable {
    case nullPointer(String)
    case invalidArgument(String)
    case bufferTooSmall(String)
    case modelLoad(String)
    case inference(String)
    case utf8(String)
    case panic(String)
    case unknown(Int32, String)

    public var errorDescription: String? {
        switch self {
        case .nullPointer(let msg),
             .invalidArgument(let msg),
             .bufferTooSmall(let msg),
             .modelLoad(let msg),
             .inference(let msg),
             .utf8(let msg),
             .panic(let msg),
             .unknown(_, let msg):
            return msg
        }
    }

    static func lastErrorMessage() -> String {
        guard let ptr = tz_last_error() else {
            return "unknown tensa-zoo error"
        }
        let msg = String(cString: ptr)
        return msg.isEmpty ? "unknown tensa-zoo error" : msg
    }

    static func fromStatus(_ status: TzStatus) -> TensaZooError {
        let msg = lastErrorMessage()
        switch status {
        case TZ_ERR_NULL_PTR:
            return .nullPointer(msg)
        case TZ_ERR_INVALID_ARG:
            return .invalidArgument(msg)
        case TZ_ERR_BUFFER_TOO_SMALL:
            return .bufferTooSmall(msg)
        case TZ_ERR_MODEL_LOAD:
            return .modelLoad(msg)
        case TZ_ERR_INFERENCE:
            return .inference(msg)
        case TZ_ERR_UTF8:
            return .utf8(msg)
        case TZ_ERR_PANIC:
            return .panic(msg)
        default:
            return .unknown(Int32(status.rawValue), msg)
        }
    }
}

@inline(__always)
private func checkStatus(_ status: TzStatus) throws {
    if status != TZ_OK {
        throw TensaZooError.fromStatus(status)
    }
}

/// Top-level library metadata for `libtensa_zoo_ffi`.
public enum TensaZoo {
    /// Library semantic version string (e.g. `"0.2.0"`).
    public static var version: String {
        guard let ptr = tz_version() else {
            return "0.0.0"
        }
        return String(cString: ptr)
    }
}

/// A 2D facial landmark point in original image pixel coordinates.
public struct FaceLandmark: Equatable, Sendable {
    public let x: Float
    public let y: Float

    public init(x: Float, y: Float) {
        self.x = x
        self.y = y
    }
}

/// Detected face bounding box and 5 facial landmarks from YuNet.
///
/// Landmark order: `[rightEye, leftEye, noseTip, rightMouthCorner, leftMouthCorner]`.
public struct FaceBox: Equatable, Sendable {
    public let x1: Float
    public let y1: Float
    public let x2: Float
    public let y2: Float
    public let score: Float
    public let landmarks: [FaceLandmark]

    init(raw: TzFaceBox) {
        self.x1 = raw.x1
        self.y1 = raw.y1
        self.x2 = raw.x2
        self.y2 = raw.y2
        self.score = raw.score
        let lm = raw.landmarks
        self.landmarks = [
            FaceLandmark(x: lm.0, y: lm.1),
            FaceLandmark(x: lm.2, y: lm.3),
            FaceLandmark(x: lm.4, y: lm.5),
            FaceLandmark(x: lm.6, y: lm.7),
            FaceLandmark(x: lm.8, y: lm.9),
        ]
    }
}

// MARK: - 1. Silero VAD v5

/// Streaming Silero VAD v5 engine (16 kHz mono, 512-sample chunks).
public final class SileroVad {
    private let handle: OpaquePointer

    /// Loads a Silero VAD v5 engine from in-memory `.svad` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_vad_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a Silero VAD v5 engine from a `.svad` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_vad_free(handle)
    }

    /// Resets internal LSTM hidden state and 64-sample lookback context.
    public func reset() throws {
        try checkStatus(tz_vad_reset(handle))
    }

    /// Processes a single 16 kHz mono PCM chunk (up to 512 samples) and returns speech probability `[0, 1]`.
    public func processChunk(_ pcm: [Float]) throws -> Float {
        var prob: Float = 0
        let status = pcm.withUnsafeBufferPointer { buf in
            tz_vad_process_chunk(handle, buf.baseAddress, buf.count, &prob)
        }
        try checkStatus(status)
        return prob
    }
}

// MARK: - 2. GTCRN Speech Enhancement

/// Streaming GTCRN 16 kHz speech denoiser.
public final class GtcrnDenoiser {
    private let handle: OpaquePointer

    /// Loads a GTCRN denoiser from in-memory `.gtcrn` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_gtcrn_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a GTCRN denoiser from a `.gtcrn` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_gtcrn_free(handle)
    }

    /// Resets internal STFT overlap buffers and recurrent network caches.
    public func reset() throws {
        try checkStatus(tz_gtcrn_reset(handle))
    }

    /// Denoises a 16 kHz mono PCM buffer, returning a sample-aligned denoised array.
    public func denoisePcm(_ pcm: [Float]) throws -> [Float] {
        if pcm.isEmpty {
            return []
        }
        var output = [Float](repeating: 0, count: pcm.count)
        var written: Int = 0
        let status = pcm.withUnsafeBufferPointer { inBuf in
            output.withUnsafeMutableBufferPointer { outBuf in
                tz_gtcrn_denoise_pcm(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    outBuf.baseAddress,
                    outBuf.count,
                    &written
                )
            }
        }
        try checkStatus(status)
        if written < output.count {
            output.removeLast(output.count - written)
        }
        return output
    }
}

// MARK: - 3. OpenWakeWord KWS

/// Streaming multi-wake-word OpenWakeWord keyword spotting engine.
public final class OpenWakeWord {
    private let handle: OpaquePointer

    /// Loads an OpenWakeWord engine from in-memory `.oww` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_oww_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads an OpenWakeWord engine from a `.oww` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_oww_free(handle)
    }

    /// Number of bundled wake-word heads.
    public var wakeWordCount: Int {
        tz_oww_wake_word_count(handle)
    }

    /// Names of all bundled wake words in score order.
    public func wakeWordNames() throws -> [String] {
        let count = wakeWordCount
        var names: [String] = []
        names.reserveCapacity(count)
        for index in 0..<count {
            var needed: Int = 0
            let probe = tz_oww_wake_word_name(handle, index, nil, 0, &needed)
            if probe != TZ_ERR_BUFFER_TOO_SMALL && probe != TZ_OK {
                throw TensaZooError.fromStatus(probe)
            }
            var buf = [CChar](repeating: 0, count: needed + 1)
            let status = buf.withUnsafeMutableBufferPointer { outBuf in
                tz_oww_wake_word_name(handle, index, outBuf.baseAddress, outBuf.count, &needed)
            }
            try checkStatus(status)
            names.append(String(cString: buf))
        }
        return names
    }

    /// Resets streaming PCM, Mel, and embedding history buffers.
    public func reset() throws {
        try checkStatus(tz_oww_reset(handle))
    }

    /// Processes 16 kHz mono PCM and returns peak probability per wake word.
    public func processPcm(_ pcm: [Float]) throws -> [Float] {
        let count = wakeWordCount
        var scores = [Float](repeating: 0, count: count)
        var outCount: Int = 0
        let status = pcm.withUnsafeBufferPointer { inBuf in
            scores.withUnsafeMutableBufferPointer { outBuf in
                tz_oww_process_pcm(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    outBuf.baseAddress,
                    outBuf.count,
                    &outCount
                )
            }
        }
        try checkStatus(status)
        return scores
    }
}

// MARK: - 4. BGE-small-zh-v1.5 Embeddings

/// `BAAI/bge-small-zh-v1.5` 512-dim Chinese/English semantic embedding engine.
public final class BgeZhEmbedder {
    private let handle: OpaquePointer

    /// Loads a BGE-small-zh engine from in-memory `.bge` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_bge_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a BGE-small-zh engine from a `.bge` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_bge_free(handle)
    }

    /// Output embedding dimensionality (512).
    public var embeddingDim: Int {
        tz_bge_dim(handle)
    }

    /// Encodes UTF-8 text into a unit-L2-normalized embedding vector.
    public func embed(_ text: String, maxLen: Int = 512) throws -> [Float] {
        let dim = embeddingDim
        var vec = [Float](repeating: 0, count: dim)
        var outDim: Int = 0
        let status = text.withCString { cStr in
            vec.withUnsafeMutableBufferPointer { outBuf in
                tz_bge_embed_text(handle, cStr, maxLen, outBuf.baseAddress, outBuf.count, &outDim)
            }
        }
        try checkStatus(status)
        return vec
    }
}

// MARK: - 5. YuNet Face Detection

/// OpenCV YuNet real-time face detection and 5-landmark engine.
public final class YuNetDetector {
    private let handle: OpaquePointer

    /// Loads a YuNet face detector from in-memory `.ynet` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_yunet_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a YuNet face detector from a `.ynet` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_yunet_free(handle)
    }

    /// Detects faces and 5 facial landmarks in an RGBA8 image (`width * height * 4` bytes).
    public func detectRgba(
        _ rgba: [UInt8],
        width: Int,
        height: Int,
        scoreThreshold: Float = 0.6,
        nmsThreshold: Float = 0.3,
        initialCapacity: Int = 64
    ) throws -> [FaceBox] {
        var capacity = max(initialCapacity, 1)
        var rawBoxes = [TzFaceBox](repeating: TzFaceBox(), count: capacity)
        var count: Int = 0

        var status = rgba.withUnsafeBufferPointer { inBuf in
            rawBoxes.withUnsafeMutableBufferPointer { outBuf in
                tz_yunet_detect_rgba(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    width,
                    height,
                    scoreThreshold,
                    nmsThreshold,
                    outBuf.baseAddress,
                    outBuf.count,
                    &count
                )
            }
        }

        if status == TZ_ERR_BUFFER_TOO_SMALL && count > capacity {
            capacity = count
            rawBoxes = [TzFaceBox](repeating: TzFaceBox(), count: capacity)
            status = rgba.withUnsafeBufferPointer { inBuf in
                rawBoxes.withUnsafeMutableBufferPointer { outBuf in
                    tz_yunet_detect_rgba(
                        handle,
                        inBuf.baseAddress,
                        inBuf.count,
                        width,
                        height,
                        scoreThreshold,
                        nmsThreshold,
                        outBuf.baseAddress,
                        outBuf.count,
                        &count
                    )
                }
            }
        }

        try checkStatus(status)
        return rawBoxes.prefix(count).map(FaceBox.init(raw:))
    }
}

// MARK: - 6. Real-ESRGAN General x4v3

/// Real-ESRGAN General x4v3 4x RGBA super-resolution engine.
public final class RealEsrganUpscaler {
    private let handle: OpaquePointer

    /// Loads a Real-ESRGAN engine from in-memory `.esr` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_esrgan_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a Real-ESRGAN engine from a `.esr` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_esrgan_free(handle)
    }

    /// Spatial upscaling factor (e.g. `4`).
    public var upscaleFactor: Int {
        tz_esrgan_scale(handle)
    }

    /// Upscales an RGBA8 image (`width * height * 4` bytes) by `upscaleFactor`.
    public func upscaleRgba(_ rgba: [UInt8], width: Int, height: Int) throws -> [UInt8] {
        let scale = upscaleFactor
        guard width > 0, height > 0, scale > 0 else {
            throw TensaZooError.invalidArgument("image dimensions and scale must be positive")
        }
        let (outW, wOv) = width.multipliedReportingOverflow(by: scale)
        let (outH, hOv) = height.multipliedReportingOverflow(by: scale)
        let (pixels, pOv) = outW.multipliedReportingOverflow(by: outH)
        let (outBytes, bOv) = pixels.multipliedReportingOverflow(by: 4)
        guard !wOv, !hOv, !pOv, !bOv else {
            throw TensaZooError.invalidArgument("upscaled image byte size overflow")
        }

        var output = [UInt8](repeating: 0, count: outBytes)
        var written: Int = 0
        let status = rgba.withUnsafeBufferPointer { inBuf in
            output.withUnsafeMutableBufferPointer { outBuf in
                tz_esrgan_upscale_rgba(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    width,
                    height,
                    outBuf.baseAddress,
                    outBuf.count,
                    &written
                )
            }
        }
        try checkStatus(status)
        return output
    }
}

// MARK: - 7. TinyStories-33M Causal LM

/// `roneneldan/TinyStories-33M` GPT-Neo causal language model engine.
public final class TinyStoriesLm {
    private let handle: OpaquePointer

    /// Loads a TinyStories-33M engine from in-memory `.tllm` checkpoint bytes.
    public init(modelData: Data) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_tinystories_create(base, modelData.count)
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
    }

    /// Loads a TinyStories-33M engine from a `.tllm` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_tinystories_free(handle)
    }

    /// Generates up to `maxNewTokens` continuing `prompt` and returns the full decoded text.
    public func generate(
        prompt: String,
        maxNewTokens: Int = 64,
        temperature: Float = 0.8,
        topK: Int = 40,
        topP: Float = 0.9,
        seed: UInt64 = 42,
        initialBufferBytes: Int = 4096
    ) throws -> String {
        var cap = max(initialBufferBytes, prompt.utf8.count + maxNewTokens * 16 + 64)
        var outBuf = [CChar](repeating: 0, count: cap)
        var outLen: Int = 0

        var status = prompt.withCString { cPrompt in
            outBuf.withUnsafeMutableBufferPointer { dst in
                tz_tinystories_generate(
                    handle,
                    cPrompt,
                    maxNewTokens,
                    temperature,
                    topK,
                    topP,
                    seed,
                    dst.baseAddress,
                    dst.count,
                    &outLen
                )
            }
        }

        if status == TZ_ERR_BUFFER_TOO_SMALL && outLen >= cap {
            cap = outLen + 1
            outBuf = [CChar](repeating: 0, count: cap)
            status = prompt.withCString { cPrompt in
                outBuf.withUnsafeMutableBufferPointer { dst in
                    tz_tinystories_generate(
                        handle,
                        cPrompt,
                        maxNewTokens,
                        temperature,
                        topK,
                        topP,
                        seed,
                        dst.baseAddress,
                        dst.count,
                        &outLen
                    )
                }
            }
        }

        try checkStatus(status)
        return String(cString: outBuf)
    }
}
