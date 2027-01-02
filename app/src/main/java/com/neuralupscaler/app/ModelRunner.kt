package com.neuralupscaler.app

import java.nio.ByteBuffer

/**
 * Runs one model input on some backend. Every runner speaks the same language to the rest of the app: a tile of
 * model-layout bytes in (RGB, NHWC or NCHW), the same layout out. Runners for float models convert to and from
 * 8-bit themselves, so the GPU pack / upload passes never need to know a model's element type.
 */
interface ModelRunner : AutoCloseable {
    /** One inference. Input and output are bytes in the model's layout, three channels. */
    fun run(tile: ByteArray): ByteArray

    /**
     * Like [run] for the frame loop: the result, read from position 0, may be a buffer the runner owns.
     * It stays valid through the next call and is overwritten by the one after that.
     */
    fun runReused(tile: ByteArray): ByteBuffer = ByteBuffer.wrap(run(tile))

    /** Redeclared so Java callers don't have to catch Exception (AutoCloseable.close() declares it). */
    override fun close()

    /** Last-run stage times in ms: converting/writing the input, running the graph, reading/converting the output. */
    val tWrite: Float
    val tRun: Float
    val tRead: Float
    val tFlip: Float
}

/** Which of two NPU power modes to keep, from timed runs of each on this phone. */
object PowerMode {
    /** Burst draws more power and makes more heat, so it is kept only when its middle run is at least 5% quicker. */
    @JvmStatic fun keepBurst(highMs: FloatArray, burstMs: FloatArray): Boolean = median(burstMs) <= median(highMs) * 0.95f

    @JvmStatic fun median(ms: FloatArray): Float = ms.sortedArray()[ms.size / 2]
}

/** Which file format a model is in, from its first bytes (a picked file's name is not always known). */
object ModelFormat {
    /** TFLite flatbuffers carry the identifier "TFL3" at bytes 4..7. */
    @JvmStatic fun isTflite(b: ByteArray): Boolean =
        b.size > 8 && b[4] == 'T'.code.toByte() && b[5] == 'F'.code.toByte() && b[6] == 'L'.code.toByte() && b[7] == '3'.code.toByte()

    /** ONNX is a protobuf ModelProto; it starts with field 1 (ir_version) as a varint, tag byte 0x08. */
    @JvmStatic fun isOnnx(b: ByteArray): Boolean = !isTflite(b) && b.size > 16 && b[0] == 0x08.toByte()
}

/** 8-bit <-> float conversions for models with float32 / float16 inputs and outputs (pixel value = byte / 255). */
object FloatIo {
    private const val INV255 = 1f / 255f

    fun bytesToFloats(src: ByteArray, dst: FloatArray) {
        for (i in src.indices) dst[i] = (src[i].toInt() and 0xFF) * INV255
    }

    fun floatsToBytes(src: FloatArray, dst: ByteArray) {
        for (i in dst.indices) {
            val v = src[i] * 255f + 0.5f
            dst[i] = (if (v <= 0f) 0 else if (v >= 255f) 255 else v.toInt()).toByte()
        }
    }

    /** IEEE half bits of [f], rounded to nearest even; overflow goes to infinity, tiny values to subnormals or zero. */
    fun floatToHalf(f: Float): Short {
        val bits = java.lang.Float.floatToRawIntBits(f)
        val sign = (bits ushr 16) and 0x8000
        val exp = (bits ushr 23) and 0xFF
        val mant = bits and 0x7FFFFF
        if (exp == 0xFF) return (sign or 0x7C00 or (if (mant != 0) 0x200 else 0)).toShort() // inf / nan
        val e = exp - 127 + 15
        if (e >= 0x1F) return (sign or 0x7C00).toShort() // overflow -> inf
        if (e <= 0) {
            if (e < -10) return sign.toShort() // too small even for a subnormal
            val m = mant or 0x800000
            val shift = 14 - e
            var h = m ushr shift
            val rem = m and ((1 shl shift) - 1)
            val half = 1 shl (shift - 1)
            if (rem > half || (rem == half && (h and 1) == 1)) h++
            return (sign or h).toShort()
        }
        var h = sign or (e shl 10) or (mant ushr 13)
        val rem = mant and 0x1FFF
        if (rem > 0x1000 || (rem == 0x1000 && (h and 1) == 1)) h++ // a carry into the exponent is correct (rounds up to the next binade or inf)
        return h.toShort()
    }

    fun halfToFloat(h: Short): Float {
        val x = h.toInt() and 0xFFFF
        val sign = (x and 0x8000) shl 16
        val exp = (x ushr 10) and 0x1F
        val mant = x and 0x3FF
        val bits = when {
            exp == 0 && mant == 0 -> sign
            exp == 0 -> { // subnormal half -> normal float
                // Shift until the leading 1 reaches bit 10. Each shift halves the value: 2^-14 down to 2^(-14 - shifts).
                var m = mant
                var shifts = 0
                while (m and 0x400 == 0) { m = m shl 1; shifts++ }
                sign or ((127 - 14 - shifts) shl 23) or ((m and 0x3FF) shl 13)
            }
            exp == 0x1F -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp - 15 + 127) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }
}
