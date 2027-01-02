package com.neuralupscaler.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FloatIoTest {
    @Test fun knownHalfValues() {
        assertEquals(0x3C00, FloatIo.floatToHalf(1f).toInt() and 0xFFFF)
        assertEquals(0x3800, FloatIo.floatToHalf(0.5f).toInt() and 0xFFFF)
        assertEquals(0xC000, FloatIo.floatToHalf(-2f).toInt() and 0xFFFF)
        assertEquals(0x7BFF, FloatIo.floatToHalf(65504f).toInt() and 0xFFFF)
        assertEquals(0x7C00, FloatIo.floatToHalf(1e9f).toInt() and 0xFFFF) // overflow -> inf
        assertEquals(0x0000, FloatIo.floatToHalf(0f).toInt() and 0xFFFF)
        assertEquals(0x0001, FloatIo.floatToHalf(5.9604645e-8f).toInt() and 0xFFFF) // smallest subnormal
        assertEquals(1f, FloatIo.halfToFloat(0x3C00.toShort()), 0f)
        assertEquals(-2f, FloatIo.halfToFloat(0xC000.toShort()), 0f)
        assertEquals(65504f, FloatIo.halfToFloat(0x7BFF.toShort()), 0f)
    }

    /** Every finite half survives half -> float -> half unchanged. */
    @Test fun everyHalfRoundTrips() {
        for (h in 0..0xFFFF) {
            val exp = (h ushr 10) and 0x1F
            if (exp == 0x1F) continue // inf / nan
            val back = FloatIo.floatToHalf(FloatIo.halfToFloat(h.toShort())).toInt() and 0xFFFF
            assertEquals("half 0x" + Integer.toHexString(h), h, back)
        }
    }

    /** Rounding: halfway between two halves goes to the even one. 1 + 2^-11 is exactly between 1.0 and 1 + 2^-10. */
    @Test fun roundsToNearestEven() {
        assertEquals(0x3C00, FloatIo.floatToHalf(1f + 1f / 2048f).toInt() and 0xFFFF)
        assertEquals(0x3C02, FloatIo.floatToHalf(1f + 3f / 2048f).toInt() and 0xFFFF)
    }

    @Test fun pixelBytesRoundTripThroughFloat() {
        val src = ByteArray(256) { it.toByte() }
        val f = FloatArray(256)
        val back = ByteArray(256)
        FloatIo.bytesToFloats(src, f)
        assertEquals(1f, f[255], 1e-6f)
        FloatIo.floatsToBytes(f, back)
        assertTrue(src.contentEquals(back))
    }

    @Test fun outputIsClamped() {
        val back = ByteArray(3)
        FloatIo.floatsToBytes(floatArrayOf(-0.3f, 0.5f, 1.7f), back)
        assertEquals(0, back[0].toInt() and 0xFF)
        assertEquals(128, back[1].toInt() and 0xFF)
        assertEquals(255, back[2].toInt() and 0xFF)
    }

    @Test fun detectsFormats() {
        val tflite = ByteArray(32).also { it[4] = 'T'.code.toByte(); it[5] = 'F'.code.toByte(); it[6] = 'L'.code.toByte(); it[7] = '3'.code.toByte() }
        val onnx = ByteArray(32).also { it[0] = 0x08 }
        assertTrue(ModelFormat.isTflite(tflite))
        assertFalse(ModelFormat.isOnnx(tflite))
        assertTrue(ModelFormat.isOnnx(onnx))
        assertFalse(ModelFormat.isTflite(onnx))
        assertFalse(ModelFormat.isOnnx(ByteArray(32)))
    }
}
