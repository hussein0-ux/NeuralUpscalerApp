package com.neuralupscaler.app

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Reference maths for the OES denoise shader (UpscaleRenderer.OES_DENOISE_FRAG): 12-tap bilateral on luma. */
class DenoiseMathTest {
    private val taps = arrayOf(
        intArrayOf(-1, -1), intArrayOf(0, -1), intArrayOf(1, -1), intArrayOf(-1, 0), intArrayOf(1, 0),
        intArrayOf(-1, 1), intArrayOf(0, 1), intArrayOf(1, 1), intArrayOf(-2, 0), intArrayOf(2, 0), intArrayOf(0, -2), intArrayOf(0, 2),
    )
    private val tapWeight = floatArrayOf(.7f, 1f, .7f, 1f, 1f, .7f, 1f, .7f, .5f, .5f, .5f, .5f)

    /** Grey image (luma = value) w x h; edges clamp like the GL texture. */
    private fun denoise(img: FloatArray, w: Int, h: Int, strength: Float): FloatArray {
        if (strength <= 0f) return img.copyOf()
        val sigma = 0.02f + 0.10f * strength
        val k = -1f / (2f * sigma * sigma)
        val out = FloatArray(img.size)
        fun at(x: Int, y: Int) = img[y.coerceIn(0, h - 1) * w + x.coerceIn(0, w - 1)]
        for (y in 0 until h) for (x in 0 until w) {
            val c = at(x, y)
            var acc = c; var wsum = 1f
            for (i in taps.indices) {
                val t = at(x + taps[i][0], y + taps[i][1])
                val d = t - c
                val wt = tapWeight[i] * exp(d * d * k)
                acc += t * wt; wsum += wt
            }
            out[y * w + x] = c + (acc / wsum - c) * min(1f, strength * 1.5f)
        }
        return out
    }

    private fun noisy(w: Int, h: Int, base: (Int, Int) -> Float, amp: Float): FloatArray {
        val rng = java.util.Random(7)
        return FloatArray(w * h) { i -> base(i % w, i / w) + (rng.nextGaussian().toFloat() * amp) }
    }

    private fun rms(a: FloatArray, b: FloatArray): Float {
        var s = 0.0
        for (i in a.indices) s += (a[i] - b[i]).toDouble() * (a[i] - b[i])
        return sqrt(s / a.size).toFloat()
    }

    @Test fun strengthZeroIsIdentity() {
        val img = noisy(16, 16, { _, _ -> 0.5f }, 0.05f)
        assertTrue(img.contentEquals(denoise(img, 16, 16, 0f)))
    }

    @Test fun flatNoiseIsReducedByHalfOrMore() {
        val clean = FloatArray(48 * 48) { 0.5f }
        val img = noisy(48, 48, { _, _ -> 0.5f }, 0.02f)
        val out = denoise(img, 48, 48, 0.6f)
        assertTrue("rms ${rms(img, clean)} -> ${rms(out, clean)}", rms(out, clean) < rms(img, clean) * 0.5f)
    }

    /** A 0.5 step must stay a step: the far side is rejected by the range weight. */
    @Test fun strongEdgeIsPreserved() {
        val w = 32; val h = 16
        val img = FloatArray(w * h) { i -> if (i % w < 16) 0.2f else 0.7f }
        val out = denoise(img, w, h, 0.6f)
        assertEquals(0.2f, out[8 * w + 15], 0.01f)
        assertEquals(0.7f, out[8 * w + 16], 0.01f)
    }

    @Test fun noisyEdgeImageGetsCloserToTheTruth() {
        val w = 48; val h = 48
        val truth = FloatArray(w * h) { i -> if (i % w < 24) 0.25f else 0.75f }
        val img = noisy(w, h, { x, _ -> if (x < 24) 0.25f else 0.75f }, 0.03f)
        for (s in listOf(0.3f, 0.6f, 1.0f)) {
            assertTrue("strength $s", rms(denoise(img, w, h, s), truth) < rms(img, truth))
        }
    }

    @Test fun moreStrengthSmoothsMoreOnFlatAreas() {
        val clean = FloatArray(40 * 40) { 0.5f }
        val img = noisy(40, 40, { _, _ -> 0.5f }, 0.02f)
        val a = rms(denoise(img, 40, 40, 0.3f), clean)
        val b = rms(denoise(img, 40, 40, 0.8f), clean)
        assertTrue("$a vs $b", b < a)
    }
}
