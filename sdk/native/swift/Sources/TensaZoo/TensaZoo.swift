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

private func createHandle(
    from modelData: Data,
    ctor: (UnsafePointer<UInt8>?, Int) -> OpaquePointer?
) throws -> OpaquePointer {
    let ptr: OpaquePointer? = modelData.withUnsafeBytes { raw in
        let base = raw.bindMemory(to: UInt8.self).baseAddress
        return ctor(base, modelData.count)
    }
    guard let handle = ptr else {
        throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
    }
    return handle
}

private func createOutHandle(
    from modelData: Data,
    ctor: (UnsafePointer<UInt8>?, Int, UnsafeMutablePointer<OpaquePointer?>?) -> TzStatus
) throws -> OpaquePointer {
    var outHandle: OpaquePointer? = nil
    let status: TzStatus = modelData.withUnsafeBytes { raw in
        let base = raw.bindMemory(to: UInt8.self).baseAddress
        return ctor(base, modelData.count, &outHandle)
    }
    try checkStatus(status)
    guard let handle = outHandle else {
        throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
    }
    return handle
}

/// Calls a UTF-8 buffer-writing FFI function with automatic resize-and-retry on
/// `TZ_ERR_BUFFER_TOO_SMALL` (for idempotent calls).
private func readUtf8WithRetry(
    initialCapacity: Int,
    retryOnSmallBuffer: Bool = true,
    invoke: (UnsafeMutablePointer<CChar>?, Int, UnsafeMutablePointer<Int>) -> TzStatus
) throws -> String {
    var cap = max(initialCapacity, 64)
    var outBuf = [CChar](repeating: 0, count: cap)
    var outLen: Int = 0

    var status = outBuf.withUnsafeMutableBufferPointer { dst in
        invoke(dst.baseAddress, dst.count, &outLen)
    }

    if retryOnSmallBuffer && status == TZ_ERR_BUFFER_TOO_SMALL && outLen >= cap {
        cap = outLen + 1
        outBuf = [CChar](repeating: 0, count: cap)
        status = outBuf.withUnsafeMutableBufferPointer { dst in
            invoke(dst.baseAddress, dst.count, &outLen)
        }
    }

    try checkStatus(status)
    return String(cString: outBuf)
}

/// Top-level library metadata for `libtensa_zoo_ffi`.
public enum TensaZoo {
    /// Library semantic version string (e.g. `"0.4.0"`).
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

/// Relevance score pair returned by `MiniLmReranker.score(query:passage:maxLen:)`.
public struct RerankScore: Equatable, Sendable {
    /// Raw cross-encoder logit.
    public let logit: Float
    /// Logistic sigmoid relevance probability in `(0, 1)`.
    public let score: Float

    public init(logit: Float, score: Float) {
        self.logit = logit
        self.score = score
    }
}

// MARK: - 1. Silero VAD v5

/// Streaming Silero VAD v5 engine (16 kHz mono, 512-sample chunks).
public final class SileroVad {
    private let handle: OpaquePointer

    /// Loads a Silero VAD v5 engine from in-memory `.svad` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_vad_create)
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
        self.handle = try createHandle(from: modelData, ctor: tz_gtcrn_create)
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
        self.handle = try createHandle(from: modelData, ctor: tz_oww_create)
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
            let name = try readUtf8WithRetry(initialCapacity: 64) { dst, cap, outLen in
                tz_oww_wake_word_name(handle, index, dst, cap, outLen)
            }
            names.append(name)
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
        self.handle = try createHandle(from: modelData, ctor: tz_bge_create)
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
        self.handle = try createHandle(from: modelData, ctor: tz_yunet_create)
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
        self.handle = try createHandle(from: modelData, ctor: tz_esrgan_create)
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
        self.handle = try createHandle(from: modelData, ctor: tz_tinystories_create)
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
        let initCap = max(initialBufferBytes, prompt.utf8.count + maxNewTokens * 16 + 64)
        return try readUtf8WithRetry(initialCapacity: initCap) { dst, cap, outLen in
            prompt.withCString { cPrompt in
                tz_tinystories_generate(
                    handle,
                    cPrompt,
                    maxNewTokens,
                    temperature,
                    topK,
                    topP,
                    seed,
                    dst,
                    cap,
                    outLen
                )
            }
        }
    }
}

// MARK: - 8. SmolLM2-135M-Instruct Chat LLM

private final class SmolLm2StreamBox {
    let handler: (String) -> Bool

    init(_ handler: @escaping (String) -> Bool) {
        self.handler = handler
    }
}

/// `HuggingFaceTB/SmolLM2-135M-Instruct` multi-turn ChatML instruction LLM with token streaming.
public final class SmolLM2 {
    private let handle: OpaquePointer

    /// Loads a SmolLM2-135M-Instruct engine from in-memory `.sllm` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_smollm2_create)
    }

    /// Loads a SmolLM2-135M-Instruct engine from a `.sllm` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_smollm2_free(handle)
    }

    /// Clears the KV-cache to start a fresh conversation.
    public func reset() throws {
        try checkStatus(tz_smollm2_reset(handle))
    }

    /// Runs a single ChatML assistant turn and returns the decoded UTF-8 reply.
    public func chat(
        user: String,
        system: String? = nil,
        maxNewTokens: Int = 128,
        temperature: Float = 0.2,
        topK: Int = 40,
        topP: Float = 0.9,
        seed: UInt64 = 42,
        initialBufferBytes: Int = 4096
    ) throws -> String {
        let initCap = max(initialBufferBytes, maxNewTokens * 16 + 256)
        return try readUtf8WithRetry(initialCapacity: initCap, retryOnSmallBuffer: false) { dst, cap, outLen in
            user.withCString { cUser in
                if let system {
                    return system.withCString { cSys in
                        tz_smollm2_chat(
                            handle,
                            cSys,
                            cUser,
                            maxNewTokens,
                            temperature,
                            topK,
                            topP,
                            seed,
                            dst,
                            cap,
                            outLen
                        )
                    }
                } else {
                    return tz_smollm2_chat(
                        handle,
                        nil,
                        cUser,
                        maxNewTokens,
                        temperature,
                        topK,
                        topP,
                        seed,
                        dst,
                        cap,
                        outLen
                    )
                }
            }
        }
    }

    /// Streams assistant reply tokens via `onToken` (return `false` to stop early, `true` to continue).
    /// Returns the number of tokens generated.
    @discardableResult
    public func chatStream(
        user: String,
        system: String? = nil,
        maxNewTokens: Int = 128,
        temperature: Float = 0.2,
        topK: Int = 40,
        topP: Float = 0.9,
        seed: UInt64 = 42,
        onToken: (String) -> Bool
    ) throws -> Int {
        var generatedTokens: Int = 0
        let status: TzStatus = withoutActuallyEscaping(onToken) { escapingHandler in
            let box = SmolLm2StreamBox(escapingHandler)
            let userData = Unmanaged.passUnretained(box).toOpaque()
            let cCallback: tz_token_callback = { tokenPtr, tokenLen, rawCtx in
                guard let rawCtx else { return 0 }
                let ctx = Unmanaged<SmolLm2StreamBox>.fromOpaque(rawCtx).takeUnretainedValue()
                let piece: String
                if let tokenPtr, tokenLen > 0 {
                    let rawBuf = UnsafeRawBufferPointer(start: tokenPtr, count: tokenLen)
                    piece = String(decoding: rawBuf, as: UTF8.self)
                } else {
                    piece = ""
                }
                return ctx.handler(piece) ? 1 : 0
            }
            return withExtendedLifetime(box) {
                user.withCString { cUser in
                    if let system {
                        return system.withCString { cSys in
                            tz_smollm2_chat_stream(
                                handle,
                                cSys,
                                cUser,
                                maxNewTokens,
                                temperature,
                                topK,
                                topP,
                                seed,
                                cCallback,
                                userData,
                                &generatedTokens
                            )
                        }
                    } else {
                        return tz_smollm2_chat_stream(
                            handle,
                            nil,
                            cUser,
                            maxNewTokens,
                            temperature,
                            topK,
                            topP,
                            seed,
                            cCallback,
                            userData,
                            &generatedTokens
                        )
                    }
                }
            }
        }
        try checkStatus(status)
        return generatedTokens
    }
}

// MARK: - 9. Glossa EN->ZH Markdown Translator

/// Pure-Rust Glossa English-to-Chinese Markdown neural machine translator.
public final class GlossaTranslator {
    private let handle: OpaquePointer

    /// Loads a Glossa translator from `.glm` model bytes, UTF-8 `vocab.json` bytes, and an
    /// optional `.glx` bilingual lexicon pack.
    public init(modelData: Data, vocabJsonData: Data, lexiconData: Data? = nil) throws {
        let ptr: OpaquePointer? = modelData.withUnsafeBytes { mRaw in
            vocabJsonData.withUnsafeBytes { vRaw in
                let mBase = mRaw.bindMemory(to: UInt8.self).baseAddress
                let vBase = vRaw.bindMemory(to: UInt8.self).baseAddress
                return tz_glossa_create(mBase, modelData.count, vBase, vocabJsonData.count)
            }
        }
        guard let handle = ptr else {
            throw TensaZooError.modelLoad(TensaZooError.lastErrorMessage())
        }
        self.handle = handle
        if let lexiconData {
            do {
                try loadLexicon(lexiconData)
            } catch {
                tz_glossa_free(handle)
                throw error
            }
        }
    }

    /// Loads a Glossa translator from `.glm`, `vocab.json`, and optional `.glx` file paths.
    public convenience init(
        modelPath: String,
        vocabJsonPath: String,
        lexiconPath: String? = nil
    ) throws {
        let modelData = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        let vocabData = try Data(contentsOf: URL(fileURLWithPath: vocabJsonPath))
        let lexData = try lexiconPath.map { try Data(contentsOf: URL(fileURLWithPath: $0)) }
        try self.init(modelData: modelData, vocabJsonData: vocabData, lexiconData: lexData)
    }

    deinit {
        tz_glossa_free(handle)
    }

    /// Loads or replaces the `.glx` bilingual lexicon + lexical shortlist pack.
    public func loadLexicon(_ lexiconData: Data) throws {
        let status = lexiconData.withUnsafeBytes { raw in
            let base = raw.bindMemory(to: UInt8.self).baseAddress
            return tz_glossa_load_lexicon(handle, base, lexiconData.count)
        }
        try checkStatus(status)
    }

    /// Translates English Markdown or plain text into Chinese.
    public func translate(_ text: String, initialBufferBytes: Int = 4096) throws -> String {
        let initCap = max(initialBufferBytes, text.utf8.count * 4 + 256)
        return try readUtf8WithRetry(initialCapacity: initCap) { dst, cap, outLen in
            text.withCString { cText in
                tz_glossa_translate(handle, cText, dst, cap, outLen)
            }
        }
    }
}

// MARK: - 10. PP-OCRv5 Mobile Bilingual OCR

/// Pure-Rust PP-OCRv5 Mobile bilingual (Chinese + English + Digits) OCR engine.
public final class PpOcrRecognizer {
    private let handle: OpaquePointer

    /// Loads a PP-OCRv5 engine from in-memory `.pocr` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_ppocr_create)
    }

    /// Loads a PP-OCRv5 engine from a `.pocr` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_ppocr_free(handle)
    }

    /// Runs end-to-end text detection + line recognition on an RGBA8 image (`width * height * 4`
    /// bytes) and returns a JSON array string of `{x1, y1, x2, y2, text, confidence}` objects.
    public func recognizeRgbaJson(
        _ rgba: [UInt8],
        width: Int,
        height: Int,
        initialBufferBytes: Int = 4096
    ) throws -> String {
        return try readUtf8WithRetry(initialCapacity: initialBufferBytes) { dst, cap, outLen in
            rgba.withUnsafeBufferPointer { inBuf in
                tz_ppocr_recognize_rgba(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    width,
                    height,
                    dst,
                    cap,
                    outLen
                )
            }
        }
    }
}

// MARK: - 11. TinyASR Bilingual ASR

/// Pure-Rust TinyASR bilingual (ZH+EN) Zapformer/Zipformer + TDT speech recognizer.
public final class TinyAsrTranscriber {
    private let handle: OpaquePointer

    /// Loads a TinyASR engine from in-memory `.tzf` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_tinyasr_create)
    }

    /// Loads a TinyASR engine from a `.tzf` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_tinyasr_free(handle)
    }

    /// Transcribes 16 kHz mono `Float` PCM audio into a UTF-8 transcript string.
    public func transcribe(
        pcm16k: [Float],
        langIndex: Int = 0,
        beamSize: Int = 1,
        initialBufferBytes: Int = 1024
    ) throws -> String {
        return try readUtf8WithRetry(initialCapacity: initialBufferBytes) { dst, cap, outLen in
            pcm16k.withUnsafeBufferPointer { inBuf in
                tz_tinyasr_transcribe(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    langIndex,
                    beamSize,
                    dst,
                    cap,
                    outLen
                )
            }
        }
    }
}

// MARK: - 12. Chotu-TTS v0.3 Streaming Speech Synthesis

/// Pure-Rust Chotu-TTS v0.3 streaming 24 kHz speech synthesis engine.
public final class ChotuTtsSynthesizer {
    private let handle: OpaquePointer

    /// Loads a Chotu-TTS v0.3 engine from in-memory `.ctts` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_chotu_tts_create)
    }

    /// Loads a Chotu-TTS v0.3 engine from a `.ctts` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_chotu_tts_free(handle)
    }

    /// Output PCM sample rate in Hz (`24000`).
    public var sampleRate: UInt32 {
        tz_chotu_tts_sample_rate(handle)
    }

    /// Resets streaming encoder/decoder KV caches, conv buffers, and overlap-add tail.
    public func reset() throws {
        try checkStatus(tz_chotu_tts_reset(handle))
    }

    /// Synthesizes 24 kHz mono PCM from phoneme IDs and an optional 224-float speaker embedding.
    public func synthesize(
        phonemeIds: [UInt32],
        voiceVec: [Float]? = nil,
        commitLen: Int = 0,
        maxSamples: Int? = nil
    ) throws -> [Float] {
        let effectiveCommit = commitLen > 0 ? commitLen : phonemeIds.count
        let cap = maxSamples ?? max(effectiveCommit * 6000, 16384)
        var outPcm = [Float](repeating: 0, count: cap)
        var written: Int = 0

        let status: TzStatus = phonemeIds.withUnsafeBufferPointer { phBuf in
            outPcm.withUnsafeMutableBufferPointer { dst in
                if let voiceVec {
                    return voiceVec.withUnsafeBufferPointer { vBuf in
                        tz_chotu_tts_synthesize(
                            handle,
                            phBuf.baseAddress,
                            phBuf.count,
                            vBuf.baseAddress,
                            vBuf.count,
                            commitLen,
                            dst.baseAddress,
                            dst.count,
                            &written
                        )
                    }
                } else {
                    return tz_chotu_tts_synthesize(
                        handle,
                        phBuf.baseAddress,
                        phBuf.count,
                        nil,
                        0,
                        commitLen,
                        dst.baseAddress,
                        dst.count,
                        &written
                    )
                }
            }
        }
        try checkStatus(status)
        if written < outPcm.count {
            outPcm.removeLast(outPcm.count - written)
        }
        return outPcm
    }
}

// MARK: - 13. MiniLM-L6-v2 Cross-Encoder Reranker

/// `cross-encoder/ms-marco-MiniLM-L-6-v2` semantic query-passage reranker.
public final class MiniLmReranker {
    private let handle: OpaquePointer

    /// Loads a MiniLM-L6-v2 reranker from in-memory `.rerank` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createHandle(from: modelData, ctor: tz_reranker_create)
    }

    /// Loads a MiniLM-L6-v2 reranker from a `.rerank` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_reranker_free(handle)
    }

    /// Scores a `(query, passage)` pair, returning both raw relevance logit and sigmoid score.
    public func score(query: String, passage: String, maxLen: Int = 512) throws -> RerankScore {
        var logit: Float = 0
        var prob: Float = 0
        let status = query.withCString { cQuery in
            passage.withCString { cPassage in
                tz_reranker_score(handle, cQuery, cPassage, maxLen, &logit, &prob)
            }
        }
        try checkStatus(status)
        return RerankScore(logit: logit, score: prob)
    }
}

// MARK: - 14. Moonshine-Tiny 27M English ASR

/// `UsefulSensors/moonshine-tiny` (27.1M) English speech recognition engine.
public final class MoonshineTranscriber {
    private let handle: OpaquePointer

    /// Loads a Moonshine-Tiny ASR engine from in-memory `.mshn` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createOutHandle(from: modelData, ctor: tz_moonshine_create)
    }

    /// Loads a Moonshine-Tiny ASR engine from a `.mshn` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_moonshine_free(handle)
    }

    /// Transcribes mono 16 kHz `Float` PCM (`[-1.0, 1.0]`) into English UTF-8 text.
    ///
    /// Passing `maxTokens == 0` uses Moonshine's duration-adaptive token budget.
    public func transcribe(
        pcm16khz: [Float],
        maxTokens: Int = 0,
        initialBufferBytes: Int = 1024
    ) throws -> String {
        return try readUtf8WithRetry(initialCapacity: initialBufferBytes) { dst, cap, outLen in
            pcm16khz.withUnsafeBufferPointer { inBuf in
                tz_moonshine_transcribe(
                    handle,
                    inBuf.baseAddress,
                    inBuf.count,
                    maxTokens,
                    dst,
                    cap,
                    outLen
                )
            }
        }
    }
}

// MARK: - 15. OpenMed-PII 33M 54-Class Privacy Redaction

/// Redaction masking style for `OpenMedPii.redactJson(_:minScore:maskStyle:)`.
public enum PiiMaskStyle: Int32, Equatable, Sendable {
    /// Replaces each detected PII span with an uppercase bracketed entity tag (e.g. `[EMAIL]`, `[SSN]`).
    case label = 0
    /// Replaces each detected PII span with fixed asterisks (`***`).
    case asterisks = 1
}

/// `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` 54-class privacy redaction and NER engine.
public final class OpenMedPii {
    private let handle: OpaquePointer

    /// Loads an OpenMed-PII engine from in-memory `.pii` checkpoint bytes.
    public init(modelData: Data) throws {
        self.handle = try createOutHandle(from: modelData, ctor: tz_pii_create)
    }

    /// Loads an OpenMed-PII engine from a `.pii` file path.
    public convenience init(modelPath: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        try self.init(modelData: data)
    }

    deinit {
        tz_pii_free(handle)
    }

    /// Detects PII entity spans with confidence `>= minScore` and returns a JSON array string.
    public func detectJson(
        _ text: String,
        minScore: Float = 0.5,
        initialBufferBytes: Int = 4096
    ) throws -> String {
        let initCap = max(initialBufferBytes, text.utf8.count * 4 + 256)
        return try readUtf8WithRetry(initialCapacity: initCap) { dst, cap, outLen in
            text.withCString { cText in
                tz_pii_detect_json(handle, cText, minScore, dst, cap, outLen)
            }
        }
    }

    /// Redacts detected PII spans with confidence `>= minScore` and returns a JSON string
    /// `{"redacted":"...","spans":[...]}`.
    public func redactJson(
        _ text: String,
        minScore: Float = 0.5,
        maskStyle: PiiMaskStyle = .label,
        initialBufferBytes: Int = 4096
    ) throws -> String {
        let initCap = max(initialBufferBytes, text.utf8.count * 4 + 256)
        return try readUtf8WithRetry(initialCapacity: initCap) { dst, cap, outLen in
            text.withCString { cText in
                tz_pii_redact_json(handle, cText, minScore, maskStyle.rawValue, dst, cap, outLen)
            }
        }
    }
}
