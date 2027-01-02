package io.tensazoo.nativeffi

import com.sun.jna.Callback
import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer
import com.sun.jna.Structure
import com.sun.jna.ptr.FloatByReference
import com.sun.jna.ptr.LongByReference
import com.sun.jna.ptr.PointerByReference
import java.io.File
import java.nio.charset.StandardCharsets

/** Status codes mirroring `TzStatus` in `tensa_zoo.h`. */
object TzStatusCode {
    const val OK = 0
    const val ERR_NULL_PTR = 1
    const val ERR_INVALID_ARG = 2
    const val ERR_BUFFER_TOO_SMALL = 3
    const val ERR_MODEL_LOAD = 4
    const val ERR_INFERENCE = 5
    const val ERR_UTF8 = 6
    const val ERR_PANIC = 7
}

/** Exception thrown when a `libtensa_zoo_ffi` call fails. */
class TensaZooException(
    val statusCode: Int,
    message: String,
) : RuntimeException("tensa-zoo error (code=$statusCode): $message")

/** 2D facial landmark point in original image pixel coordinates. */
data class FaceLandmark(val x: Float, val y: Float)

/** Decoded YuNet face bounding box and 5 facial landmarks. */
data class FaceBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val landmarks: List<FaceLandmark>,
)

/** Relevance score pair returned by [MiniLmReranker.score]. */
data class RerankScore(
    val logit: Float,
    val score: Float,
)

/** JNA struct matching `TzFaceBox` in `tensa_zoo.h`. */
@Structure.FieldOrder("x1", "y1", "x2", "y2", "score", "landmarks")
open class TzFaceBoxStruct : Structure {
    @JvmField var x1: Float = 0f
    @JvmField var y1: Float = 0f
    @JvmField var x2: Float = 0f
    @JvmField var y2: Float = 0f
    @JvmField var score: Float = 0f
    @JvmField var landmarks: FloatArray = FloatArray(10)

    constructor() : super()
    constructor(p: Pointer?) : super(p) {
        read()
    }

    fun toFaceBox(): FaceBox =
        FaceBox(
            x1 = x1,
            y1 = y1,
            x2 = x2,
            y2 = y2,
            score = score,
            landmarks = List(5) { i -> FaceLandmark(landmarks[i * 2], landmarks[i * 2 + 1]) },
        )
}

/** JNA callback matching `tz_token_callback` in `tensa_zoo.h`. */
fun interface TzTokenCallback : Callback {
    /** Return `0` to stop generation early, or non-zero to continue. */
    fun invoke(tokenUtf8: Pointer?, tokenLen: Long, userData: Pointer?): Int
}

/** JNA binding interface matching every exported symbol in `tensa_zoo.h`. */
interface TensaZooNative : Library {
    fun tz_version(): String
    fun tz_last_error(): String

    // 1. Silero VAD v5
    fun tz_vad_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_vad_free(handle: Pointer?)
    fun tz_vad_reset(handle: Pointer): Int
    fun tz_vad_process_chunk(
        handle: Pointer,
        pcm: FloatArray,
        pcmLen: Long,
        outProb: FloatByReference,
    ): Int

    // 2. GTCRN
    fun tz_gtcrn_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_gtcrn_free(handle: Pointer?)
    fun tz_gtcrn_reset(handle: Pointer): Int
    fun tz_gtcrn_denoise_pcm(
        handle: Pointer,
        pcmIn: FloatArray,
        pcmLen: Long,
        pcmOut: FloatArray,
        outCap: Long,
        outWritten: LongByReference?,
    ): Int

    // 3. OpenWakeWord
    fun tz_oww_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_oww_free(handle: Pointer?)
    fun tz_oww_reset(handle: Pointer): Int
    fun tz_oww_wake_word_count(handle: Pointer): Long
    fun tz_oww_wake_word_name(
        handle: Pointer,
        index: Long,
        outBuf: ByteArray?,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    fun tz_oww_process_pcm(
        handle: Pointer,
        pcmIn: FloatArray,
        pcmLen: Long,
        scoresOut: FloatArray,
        scoresCap: Long,
        outCount: LongByReference?,
    ): Int

    // 4. BGE-small-zh-v1.5
    fun tz_bge_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_bge_free(handle: Pointer?)
    fun tz_bge_dim(handle: Pointer): Long
    fun tz_bge_embed_text(
        handle: Pointer,
        textUtf8: String,
        maxLen: Long,
        outVec: FloatArray,
        outCap: Long,
        outDim: LongByReference?,
    ): Int

    // 5. YuNet
    fun tz_yunet_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_yunet_free(handle: Pointer?)
    fun tz_yunet_detect_rgba(
        handle: Pointer,
        rgba: ByteArray,
        rgbaLen: Long,
        width: Long,
        height: Long,
        scoreThresh: Float,
        nmsThresh: Float,
        outBoxes: Array<TzFaceBoxStruct>?,
        outCap: Long,
        outCount: LongByReference,
    ): Int

    // 6. Real-ESRGAN
    fun tz_esrgan_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_esrgan_free(handle: Pointer?)
    fun tz_esrgan_scale(handle: Pointer): Long
    fun tz_esrgan_upscale_rgba(
        handle: Pointer,
        rgba: ByteArray,
        rgbaLen: Long,
        width: Long,
        height: Long,
        outRgba: ByteArray,
        outCap: Long,
        outWritten: LongByReference?,
    ): Int

    // 7. TinyStories-33M
    fun tz_tinystories_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_tinystories_free(handle: Pointer?)
    fun tz_tinystories_generate(
        handle: Pointer,
        promptUtf8: String,
        maxNewTokens: Long,
        temperature: Float,
        topK: Long,
        topP: Float,
        seed: Long,
        outBuf: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    // 8. SmolLM2-135M-Instruct
    fun tz_smollm2_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_smollm2_free(handle: Pointer?)
    fun tz_smollm2_reset(handle: Pointer): Int
    fun tz_smollm2_chat(
        handle: Pointer,
        systemUtf8: String?,
        userUtf8: String,
        maxNewTokens: Long,
        temperature: Float,
        topK: Long,
        topP: Float,
        seed: Long,
        outBuf: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    fun tz_smollm2_chat_stream(
        handle: Pointer,
        systemUtf8: String?,
        userUtf8: String,
        maxNewTokens: Long,
        temperature: Float,
        topK: Long,
        topP: Float,
        seed: Long,
        callback: TzTokenCallback,
        userData: Pointer?,
        outTokensGenerated: LongByReference?,
    ): Int

    // 9. Glossa EN->ZH
    fun tz_glossa_create(
        modelBytes: ByteArray,
        modelLen: Long,
        vocabJsonBytes: ByteArray,
        vocabJsonLen: Long,
    ): Pointer?

    fun tz_glossa_free(handle: Pointer?)
    fun tz_glossa_load_lexicon(
        handle: Pointer,
        lexiconBytes: ByteArray,
        lexiconLen: Long,
    ): Int

    fun tz_glossa_translate(
        handle: Pointer,
        textUtf8: String,
        outBuf: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    // 10. PP-OCRv5 Mobile
    fun tz_ppocr_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_ppocr_free(handle: Pointer?)
    fun tz_ppocr_recognize_rgba(
        handle: Pointer,
        rgba: ByteArray,
        rgbaLen: Long,
        width: Long,
        height: Long,
        outJsonBuf: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    // 11. TinyASR
    fun tz_tinyasr_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_tinyasr_free(handle: Pointer?)
    fun tz_tinyasr_transcribe(
        handle: Pointer,
        pcm16k: FloatArray,
        pcmLen: Long,
        langIdx: Long,
        beamSize: Long,
        outBuf: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    // 12. Chotu-TTS v0.3
    fun tz_chotu_tts_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_chotu_tts_free(handle: Pointer?)
    fun tz_chotu_tts_reset(handle: Pointer): Int
    fun tz_chotu_tts_sample_rate(handle: Pointer): Int
    fun tz_chotu_tts_synthesize(
        handle: Pointer,
        phonemeIds: IntArray,
        phonemeLen: Long,
        voiceVec: FloatArray?,
        voiceLen: Long,
        commitLen: Long,
        pcmOut: FloatArray,
        outCap: Long,
        outWritten: LongByReference?,
    ): Int

    // 13. MiniLM-L6-v2 Reranker
    fun tz_reranker_create(modelBytes: ByteArray, modelLen: Long): Pointer?
    fun tz_reranker_free(handle: Pointer?)
    fun tz_reranker_score(
        handle: Pointer,
        queryUtf8: String,
        passageUtf8: String,
        maxLen: Long,
        outLogit: FloatByReference?,
        outScore: FloatByReference?,
    ): Int

    // 14. Moonshine-Tiny 27M English ASR
    fun tz_moonshine_create(bytes: ByteArray, len: Long, out: PointerByReference): Int
    fun tz_moonshine_free(handle: Pointer?)
    fun tz_moonshine_transcribe(
        handle: Pointer,
        pcm16khz: FloatArray,
        numSamples: Long,
        maxTokens: Long,
        outUtf8: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    // 15. OpenMed-PII 33M 54-Class Privacy Redaction
    fun tz_pii_create(bytes: ByteArray, len: Long, out: PointerByReference): Int
    fun tz_pii_free(handle: Pointer?)
    fun tz_pii_detect_json(
        handle: Pointer,
        textUtf8: String,
        minScore: Float,
        outJson: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    fun tz_pii_redact_json(
        handle: Pointer,
        textUtf8: String,
        minScore: Float,
        maskStyle: Int,
        outJson: ByteArray,
        outCap: Long,
        outLen: LongByReference?,
    ): Int

    companion object {
        val INSTANCE: TensaZooNative by lazy {
            Native.load("tensa_zoo_ffi", TensaZooNative::class.java)
        }
    }
}

/**
 * Zero-dependency direct JNI bridge matching `sdk/native/src/jni.rs` (`--features jni`).
 *
 * Use this object on Android when building `libtensa_zoo_ffi.so` with `--features jni` to avoid
 * shipping JNA (`net.java.dev.jna`) in your APK. Every method throws `RuntimeException` on error
 * and matches the exact `Java_io_tensazoo_nativeffi_TensaZooJni_*` C-ABI symbols.
 */
object TensaZooJni {
    init {
        System.loadLibrary("tensa_zoo_ffi")
    }

    @JvmStatic external fun version(): String
    @JvmStatic external fun lastError(): String

    // Silero VAD v5
    @JvmStatic external fun vadCreate(modelBytes: ByteArray): Long
    @JvmStatic external fun vadFree(handle: Long)
    @JvmStatic external fun vadReset(handle: Long)
    @JvmStatic external fun vadProcessChunk(handle: Long, pcm: FloatArray): Float

    // BGE-small-zh-v1.5
    @JvmStatic external fun bgeCreate(modelBytes: ByteArray): Long
    @JvmStatic external fun bgeFree(handle: Long)
    @JvmStatic external fun bgeDim(handle: Long): Int
    @JvmStatic external fun bgeEmbedText(handle: Long, text: String, maxLen: Int): FloatArray

    // MiniLM-L6-v2 Reranker (returns 2-element FloatArray [logit, sigmoidScore])
    @JvmStatic external fun rerankerCreate(modelBytes: ByteArray): Long
    @JvmStatic external fun rerankerFree(handle: Long)
    @JvmStatic external fun rerankerScore(
        handle: Long,
        query: String,
        passage: String,
        maxLen: Int,
    ): FloatArray

    // OpenMed-PII 33M
    @JvmStatic external fun piiCreate(modelBytes: ByteArray): Long
    @JvmStatic external fun piiFree(handle: Long)
    @JvmStatic external fun piiDetectJson(handle: Long, text: String, minScore: Float): String
    @JvmStatic external fun piiRedactJson(
        handle: Long,
        text: String,
        minScore: Float,
        maskStyle: Int,
    ): String

    // Moonshine-Tiny 27M
    @JvmStatic external fun moonshineCreate(modelBytes: ByteArray): Long
    @JvmStatic external fun moonshineFree(handle: Long)
    @JvmStatic external fun moonshineTranscribe(
        handle: Long,
        pcm16khz: FloatArray,
        maxTokens: Int,
    ): String

    // SmolLM2-135M-Instruct
    @JvmStatic external fun smollm2Create(modelBytes: ByteArray): Long
    @JvmStatic external fun smollm2Free(handle: Long)
    @JvmStatic external fun smollm2Reset(handle: Long)
    @JvmStatic external fun smollm2Chat(
        handle: Long,
        systemPrompt: String?,
        userPrompt: String,
        maxNewTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
    ): String

    // Glossa EN->ZH
    @JvmStatic external fun glossaCreate(modelBytes: ByteArray, vocabJsonBytes: ByteArray): Long
    @JvmStatic external fun glossaFree(handle: Long)
    @JvmStatic external fun glossaLoadLexicon(handle: Long, lexiconBytes: ByteArray)
    @JvmStatic external fun glossaTranslate(handle: Long, text: String): String
}

/** Library-level helpers for `libtensa_zoo_ffi`. */
object TensaZoo {
    /** Returns the semantic version string of the loaded native library. */
    fun version(): String = TensaZooNative.INSTANCE.tz_version()

    internal fun lastError(): String {
        val err = TensaZooNative.INSTANCE.tz_last_error()
        return err.ifEmpty { "unknown tensa-zoo error" }
    }

    internal fun checkStatus(status: Int) {
        if (status != TzStatusCode.OK) {
            throw TensaZooException(status, lastError())
        }
    }

    internal inline fun readUtf8WithRetry(
        initialCap: Int,
        retryOnSmallBuffer: Boolean = true,
        invoke: (ByteArray, Long, LongByReference) -> Int,
    ): String {
        var cap = maxOf(initialCap, 64)
        var outBuf = ByteArray(cap)
        val outLen = LongByReference()
        var status = invoke(outBuf, outBuf.size.toLong(), outLen)
        if (retryOnSmallBuffer && status == TzStatusCode.ERR_BUFFER_TOO_SMALL && outLen.value >= cap) {
            cap = outLen.value.toInt() + 1
            outBuf = ByteArray(cap)
            status = invoke(outBuf, outBuf.size.toLong(), outLen)
        }
        checkStatus(status)
        return String(outBuf, 0, outLen.value.toInt(), StandardCharsets.UTF_8)
    }
}

/** Streaming Silero VAD v5 engine (16 kHz mono, 512-sample chunks). */
class SileroVad(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_vad_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("SileroVad has been closed")

    fun reset() {
        TensaZoo.checkStatus(TensaZooNative.INSTANCE.tz_vad_reset(requireHandle()))
    }

    fun processChunk(pcm: FloatArray): Float {
        val outProb = FloatByReference()
        val status = TensaZooNative.INSTANCE.tz_vad_process_chunk(
            requireHandle(),
            pcm,
            pcm.size.toLong(),
            outProb,
        )
        TensaZoo.checkStatus(status)
        return outProb.value
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_vad_free(ptr)
        }
    }
}

/** Streaming GTCRN 16 kHz speech denoiser. */
class GtcrnDenoiser(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_gtcrn_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("GtcrnDenoiser has been closed")

    fun reset() {
        TensaZoo.checkStatus(TensaZooNative.INSTANCE.tz_gtcrn_reset(requireHandle()))
    }

    fun denoisePcm(pcm: FloatArray): FloatArray {
        if (pcm.isEmpty()) return FloatArray(0)
        val out = FloatArray(pcm.size)
        val written = LongByReference()
        val status = TensaZooNative.INSTANCE.tz_gtcrn_denoise_pcm(
            requireHandle(),
            pcm,
            pcm.size.toLong(),
            out,
            out.size.toLong(),
            written,
        )
        TensaZoo.checkStatus(status)
        return out
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_gtcrn_free(ptr)
        }
    }
}

/** Streaming multi-wake-word OpenWakeWord keyword spotting engine. */
class OpenWakeWord(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_oww_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("OpenWakeWord has been closed")

    val wakeWordCount: Int
        get() = TensaZooNative.INSTANCE.tz_oww_wake_word_count(requireHandle()).toInt()

    fun wakeWordNames(): List<String> {
        val h = requireHandle()
        val count = wakeWordCount
        return List(count) { idx ->
            TensaZoo.readUtf8WithRetry(64) { buf, cap, lenRef ->
                TensaZooNative.INSTANCE.tz_oww_wake_word_name(h, idx.toLong(), buf, cap, lenRef)
            }
        }
    }

    fun reset() {
        TensaZoo.checkStatus(TensaZooNative.INSTANCE.tz_oww_reset(requireHandle()))
    }

    fun processPcm(pcm: FloatArray): FloatArray {
        val h = requireHandle()
        val count = wakeWordCount
        val scores = FloatArray(count)
        val outCount = LongByReference()
        val status = TensaZooNative.INSTANCE.tz_oww_process_pcm(
            h,
            pcm,
            pcm.size.toLong(),
            scores,
            scores.size.toLong(),
            outCount,
        )
        TensaZoo.checkStatus(status)
        return scores
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_oww_free(ptr)
        }
    }
}

/** `BAAI/bge-small-zh-v1.5` 512-dim Chinese/English semantic embedding engine. */
class BgeZhEmbedder(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_bge_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("BgeZhEmbedder has been closed")

    val embeddingDim: Int
        get() = TensaZooNative.INSTANCE.tz_bge_dim(requireHandle()).toInt()

    fun embed(text: String, maxLen: Int = 512): FloatArray {
        val h = requireHandle()
        val dim = embeddingDim
        val out = FloatArray(dim)
        val outDim = LongByReference()
        val status = TensaZooNative.INSTANCE.tz_bge_embed_text(
            h,
            text,
            maxLen.toLong(),
            out,
            out.size.toLong(),
            outDim,
        )
        TensaZoo.checkStatus(status)
        return out
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_bge_free(ptr)
        }
    }
}

/** OpenCV YuNet real-time face detection and 5-landmark engine. */
class YuNetDetector(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_yunet_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("YuNetDetector has been closed")

    @Suppress("UNCHECKED_CAST")
    fun detectRgba(
        rgba: ByteArray,
        width: Int,
        height: Int,
        scoreThresh: Float = 0.6f,
        nmsThresh: Float = 0.3f,
        initialCapacity: Int = 64,
    ): List<FaceBox> {
        val h = requireHandle()
        var cap = maxOf(initialCapacity, 1)
        var boxes = TzFaceBoxStruct().toArray(cap) as Array<TzFaceBoxStruct>
        val outCount = LongByReference()

        var status = TensaZooNative.INSTANCE.tz_yunet_detect_rgba(
            h,
            rgba,
            rgba.size.toLong(),
            width.toLong(),
            height.toLong(),
            scoreThresh,
            nmsThresh,
            boxes,
            cap.toLong(),
            outCount,
        )

        if (status == TzStatusCode.ERR_BUFFER_TOO_SMALL && outCount.value > cap) {
            cap = outCount.value.toInt()
            boxes = TzFaceBoxStruct().toArray(cap) as Array<TzFaceBoxStruct>
            status = TensaZooNative.INSTANCE.tz_yunet_detect_rgba(
                h,
                rgba,
                rgba.size.toLong(),
                width.toLong(),
                height.toLong(),
                scoreThresh,
                nmsThresh,
                boxes,
                cap.toLong(),
                outCount,
            )
        }

        TensaZoo.checkStatus(status)
        val n = outCount.value.toInt()
        return List(n) { i ->
            boxes[i].read()
            boxes[i].toFaceBox()
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_yunet_free(ptr)
        }
    }
}

/** Real-ESRGAN General x4v3 4x RGBA super-resolution engine. */
class RealEsrganUpscaler(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_esrgan_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("RealEsrganUpscaler has been closed")

    val upscaleFactor: Int
        get() = TensaZooNative.INSTANCE.tz_esrgan_scale(requireHandle()).toInt()

    fun upscaleRgba(rgba: ByteArray, width: Int, height: Int): ByteArray {
        val h = requireHandle()
        val scale = upscaleFactor
        val outLen = Math.multiplyExact(
            Math.multiplyExact(Math.multiplyExact(width, scale), Math.multiplyExact(height, scale)),
            4,
        )
        val out = ByteArray(outLen)
        val written = LongByReference()
        val status = TensaZooNative.INSTANCE.tz_esrgan_upscale_rgba(
            h,
            rgba,
            rgba.size.toLong(),
            width.toLong(),
            height.toLong(),
            out,
            out.size.toLong(),
            written,
        )
        TensaZoo.checkStatus(status)
        return out
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_esrgan_free(ptr)
        }
    }
}

/** `roneneldan/TinyStories-33M` GPT-Neo causal language model engine. */
class TinyStoriesLm(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_tinystories_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("TinyStoriesLm has been closed")

    fun generate(
        prompt: String,
        maxNewTokens: Int = 64,
        temperature: Float = 0.8f,
        topK: Int = 40,
        topP: Float = 0.9f,
        seed: Long = 42L,
        initialBufferBytes: Int = 4096,
    ): String {
        val h = requireHandle()
        val initCap = maxOf(
            initialBufferBytes,
            prompt.toByteArray(StandardCharsets.UTF_8).size + maxNewTokens * 16 + 64,
        )
        return TensaZoo.readUtf8WithRetry(initCap) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_tinystories_generate(
                h,
                prompt,
                maxNewTokens.toLong(),
                temperature,
                topK.toLong(),
                topP,
                seed,
                outBuf,
                cap,
                outLen,
            )
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_tinystories_free(ptr)
        }
    }
}

/** `HuggingFaceTB/SmolLM2-135M-Instruct` multi-turn ChatML LLM with token streaming. */
class SmolLm2(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_smollm2_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("SmolLm2 has been closed")

    fun reset() {
        TensaZoo.checkStatus(TensaZooNative.INSTANCE.tz_smollm2_reset(requireHandle()))
    }

    fun chat(
        user: String,
        system: String? = null,
        maxNewTokens: Int = 128,
        temperature: Float = 0.2f,
        topK: Int = 40,
        topP: Float = 0.9f,
        seed: Long = 42L,
        initialBufferBytes: Int = 4096,
    ): String {
        val h = requireHandle()
        val initCap = maxOf(initialBufferBytes, maxNewTokens * 16 + 256)
        return TensaZoo.readUtf8WithRetry(initCap, retryOnSmallBuffer = false) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_smollm2_chat(
                h,
                system,
                user,
                maxNewTokens.toLong(),
                temperature,
                topK.toLong(),
                topP,
                seed,
                outBuf,
                cap,
                outLen,
            )
        }
    }

    /**
     * Streams tokens via [onToken] (return `false` to stop generation early, `true` to continue).
     * Returns the total number of tokens generated.
     */
    fun chatStream(
        user: String,
        system: String? = null,
        maxNewTokens: Int = 128,
        temperature: Float = 0.2f,
        topK: Int = 40,
        topP: Float = 0.9f,
        seed: Long = 42L,
        onToken: (String) -> Boolean,
    ): Int {
        val h = requireHandle()
        val generated = LongByReference()
        val callback = TzTokenCallback { tokenPtr, tokenLen, _ ->
            val len = tokenLen.toInt()
            val piece = if (tokenPtr != null && len > 0) {
                String(tokenPtr.getByteArray(0L, len), StandardCharsets.UTF_8)
            } else {
                ""
            }
            if (onToken(piece)) 1 else 0
        }
        val status = TensaZooNative.INSTANCE.tz_smollm2_chat_stream(
            h,
            system,
            user,
            maxNewTokens.toLong(),
            temperature,
            topK.toLong(),
            topP,
            seed,
            callback,
            null,
            generated,
        )
        TensaZoo.checkStatus(status)
        return generated.value.toInt()
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_smollm2_free(ptr)
        }
    }
}

/** Pure-Rust Glossa English-to-Chinese Markdown neural machine translator. */
class GlossaTranslator(
    modelBytes: ByteArray,
    vocabJsonBytes: ByteArray,
    lexiconBytes: ByteArray? = null,
) : AutoCloseable {
    private var handle: Pointer?

    constructor(
        modelFile: File,
        vocabJsonFile: File,
        lexiconFile: File? = null,
    ) : this(
        modelFile.readBytes(),
        vocabJsonFile.readBytes(),
        lexiconFile?.readBytes(),
    )

    init {
        val ptr = TensaZooNative.INSTANCE.tz_glossa_create(
            modelBytes,
            modelBytes.size.toLong(),
            vocabJsonBytes,
            vocabJsonBytes.size.toLong(),
        ) ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
        handle = ptr
        if (lexiconBytes != null) {
            try {
                loadLexicon(lexiconBytes)
            } catch (t: Throwable) {
                close()
                throw t
            }
        }
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("GlossaTranslator has been closed")

    fun loadLexicon(lexiconBytes: ByteArray) {
        val status = TensaZooNative.INSTANCE.tz_glossa_load_lexicon(
            requireHandle(),
            lexiconBytes,
            lexiconBytes.size.toLong(),
        )
        TensaZoo.checkStatus(status)
    }

    fun translate(text: String, initialBufferBytes: Int = 4096): String {
        val h = requireHandle()
        val initCap = maxOf(
            initialBufferBytes,
            text.toByteArray(StandardCharsets.UTF_8).size * 4 + 256,
        )
        return TensaZoo.readUtf8WithRetry(initCap) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_glossa_translate(h, text, outBuf, cap, outLen)
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_glossa_free(ptr)
        }
    }
}

/** Pure-Rust PP-OCRv5 Mobile bilingual text detection & recognition engine. */
class PpOcrRecognizer(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_ppocr_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("PpOcrRecognizer has been closed")

    /** Returns a JSON array string of `{x1, y1, x2, y2, text, confidence}` objects. */
    fun recognizeRgbaJson(
        rgba: ByteArray,
        width: Int,
        height: Int,
        initialBufferBytes: Int = 4096,
    ): String {
        val h = requireHandle()
        return TensaZoo.readUtf8WithRetry(initialBufferBytes) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_ppocr_recognize_rgba(
                h,
                rgba,
                rgba.size.toLong(),
                width.toLong(),
                height.toLong(),
                outBuf,
                cap,
                outLen,
            )
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_ppocr_free(ptr)
        }
    }
}

/** Pure-Rust TinyASR bilingual (ZH+EN) speech recognition engine. */
class TinyAsrTranscriber(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_tinyasr_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("TinyAsrTranscriber has been closed")

    fun transcribe(
        pcm16k: FloatArray,
        langIdx: Int = 0,
        beamSize: Int = 1,
        initialBufferBytes: Int = 1024,
    ): String {
        val h = requireHandle()
        return TensaZoo.readUtf8WithRetry(initialBufferBytes) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_tinyasr_transcribe(
                h,
                pcm16k,
                pcm16k.size.toLong(),
                langIdx.toLong(),
                beamSize.toLong(),
                outBuf,
                cap,
                outLen,
            )
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_tinyasr_free(ptr)
        }
    }
}

/** Pure-Rust Chotu-TTS v0.3 streaming 24 kHz speech synthesizer. */
class ChotuTtsSynthesizer(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_chotu_tts_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("ChotuTtsSynthesizer has been closed")

    val sampleRate: Int
        get() = TensaZooNative.INSTANCE.tz_chotu_tts_sample_rate(requireHandle())

    fun reset() {
        TensaZoo.checkStatus(TensaZooNative.INSTANCE.tz_chotu_tts_reset(requireHandle()))
    }

    fun synthesize(
        phonemeIds: IntArray,
        voiceVec: FloatArray? = null,
        commitLen: Int = 0,
        maxSamples: Int? = null,
    ): FloatArray {
        val h = requireHandle()
        val effectiveCommit = if (commitLen > 0) commitLen else phonemeIds.size
        val cap = maxSamples ?: maxOf(effectiveCommit * 6000, 16384)
        val out = FloatArray(cap)
        val written = LongByReference()
        val status = TensaZooNative.INSTANCE.tz_chotu_tts_synthesize(
            h,
            phonemeIds,
            phonemeIds.size.toLong(),
            voiceVec,
            (voiceVec?.size ?: 0).toLong(),
            commitLen.toLong(),
            out,
            out.size.toLong(),
            written,
        )
        TensaZoo.checkStatus(status)
        val n = written.value.toInt()
        return if (n < out.size) out.copyOf(n) else out
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_chotu_tts_free(ptr)
        }
    }
}

/** `cross-encoder/ms-marco-MiniLM-L-6-v2` semantic query-passage reranker. */
class MiniLmReranker(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        handle = TensaZooNative.INSTANCE.tz_reranker_create(modelBytes, modelBytes.size.toLong())
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("MiniLmReranker has been closed")

    fun score(query: String, passage: String, maxLen: Int = 512): RerankScore {
        val logit = FloatByReference()
        val prob = FloatByReference()
        val status = TensaZooNative.INSTANCE.tz_reranker_score(
            requireHandle(),
            query,
            passage,
            maxLen.toLong(),
            logit,
            prob,
        )
        TensaZoo.checkStatus(status)
        return RerankScore(logit = logit.value, score = prob.value)
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_reranker_free(ptr)
        }
    }
}

/** `UsefulSensors/moonshine-tiny` (27.1M) English speech recognition engine. */
class MoonshineTranscriber(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        val out = PointerByReference()
        val status = TensaZooNative.INSTANCE.tz_moonshine_create(
            modelBytes,
            modelBytes.size.toLong(),
            out,
        )
        TensaZoo.checkStatus(status)
        handle = out.value
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("MoonshineTranscriber has been closed")

    fun transcribe(
        pcm16khz: FloatArray,
        maxTokens: Int = 0,
        initialBufferBytes: Int = 1024,
    ): String {
        val h = requireHandle()
        return TensaZoo.readUtf8WithRetry(initialBufferBytes) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_moonshine_transcribe(
                h,
                pcm16khz,
                pcm16khz.size.toLong(),
                maxTokens.toLong(),
                outBuf,
                cap,
                outLen,
            )
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_moonshine_free(ptr)
        }
    }
}

/** Redaction masking style for [OpenMedPii.redactJson]. */
enum class PiiMaskStyle(val rawValue: Int) {
    /** Bracketed entity label tag (e.g. `[EMAIL]`, `[SSN]`). */
    LABEL(0),

    /** Fixed asterisks (`***`). */
    ASTERISKS(1),
}

/** `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1` 54-class privacy redaction and NER engine. */
class OpenMedPii(modelBytes: ByteArray) : AutoCloseable {
    private var handle: Pointer?

    constructor(modelFile: File) : this(modelFile.readBytes())

    init {
        val out = PointerByReference()
        val status = TensaZooNative.INSTANCE.tz_pii_create(
            modelBytes,
            modelBytes.size.toLong(),
            out,
        )
        TensaZoo.checkStatus(status)
        handle = out.value
            ?: throw TensaZooException(TzStatusCode.ERR_MODEL_LOAD, TensaZoo.lastError())
    }

    private fun requireHandle(): Pointer =
        handle ?: throw IllegalStateException("OpenMedPii has been closed")

    fun detectJson(
        text: String,
        minScore: Float = 0.5f,
        initialBufferBytes: Int = 4096,
    ): String {
        val h = requireHandle()
        val initCap = maxOf(initialBufferBytes, text.toByteArray(StandardCharsets.UTF_8).size * 4 + 256)
        return TensaZoo.readUtf8WithRetry(initCap) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_pii_detect_json(h, text, minScore, outBuf, cap, outLen)
        }
    }

    fun redactJson(
        text: String,
        minScore: Float = 0.5f,
        maskStyle: PiiMaskStyle = PiiMaskStyle.LABEL,
        initialBufferBytes: Int = 4096,
    ): String {
        val h = requireHandle()
        val initCap = maxOf(initialBufferBytes, text.toByteArray(StandardCharsets.UTF_8).size * 4 + 256)
        return TensaZoo.readUtf8WithRetry(initCap) { outBuf, cap, outLen ->
            TensaZooNative.INSTANCE.tz_pii_redact_json(
                h,
                text,
                minScore,
                maskStyle.rawValue,
                outBuf,
                cap,
                outLen,
            )
        }
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_pii_free(ptr)
        }
    }
}
