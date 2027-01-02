package io.tensazoo.nativeffi

import com.sun.jna.Library
import com.sun.jna.Native
import com.sun.jna.Pointer
import com.sun.jna.Structure
import com.sun.jna.ptr.FloatByReference
import com.sun.jna.ptr.LongByReference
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

    companion object {
        val INSTANCE: TensaZooNative by lazy {
            Native.load("tensa_zoo_ffi", TensaZooNative::class.java)
        }
    }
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
            val lenRef = LongByReference()
            val probe = TensaZooNative.INSTANCE.tz_oww_wake_word_name(h, idx.toLong(), null, 0L, lenRef)
            if (probe != TzStatusCode.ERR_BUFFER_TOO_SMALL && probe != TzStatusCode.OK) {
                TensaZoo.checkStatus(probe)
            }
            val buf = ByteArray(lenRef.value.toInt() + 1)
            val status = TensaZooNative.INSTANCE.tz_oww_wake_word_name(
                h,
                idx.toLong(),
                buf,
                buf.size.toLong(),
                lenRef,
            )
            TensaZoo.checkStatus(status)
            String(buf, 0, lenRef.value.toInt(), StandardCharsets.UTF_8)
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
        var cap = maxOf(initialBufferBytes, prompt.toByteArray(StandardCharsets.UTF_8).size + maxNewTokens * 16 + 64)
        var outBuf = ByteArray(cap)
        val outLen = LongByReference()

        var status = TensaZooNative.INSTANCE.tz_tinystories_generate(
            h,
            prompt,
            maxNewTokens.toLong(),
            temperature,
            topK.toLong(),
            topP,
            seed,
            outBuf,
            outBuf.size.toLong(),
            outLen,
        )

        if (status == TzStatusCode.ERR_BUFFER_TOO_SMALL && outLen.value >= cap) {
            cap = outLen.value.toInt() + 1
            outBuf = ByteArray(cap)
            status = TensaZooNative.INSTANCE.tz_tinystories_generate(
                h,
                prompt,
                maxNewTokens.toLong(),
                temperature,
                topK.toLong(),
                topP,
                seed,
                outBuf,
                outBuf.size.toLong(),
                outLen,
            )
        }

        TensaZoo.checkStatus(status)
        return String(outBuf, 0, outLen.value.toInt(), StandardCharsets.UTF_8)
    }

    override fun close() {
        val ptr = handle
        if (ptr != null) {
            handle = null
            TensaZooNative.INSTANCE.tz_tinystories_free(ptr)
        }
    }
}
