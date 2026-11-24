package com.neuralupscaler.app

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Reference maths for two shaders:
 *  - temporal denoise in UpscaleRenderer.OES_DENOISE_FRAG: out = mix(spatial, history, amt * 0.85 * exp(-d^2 / (2 * 0.03^2))),
 *    d = mean of the 5-tap luma neighbourhood of the new frame minus the same of the history.
 *  - deband in look.frag: average 7 samples along a line if every sample is within a threshold of the centre pixel.
 */
class CleanMathTest {
    // ---- temporal ----
    private fun temporalWeight(amt: Float, d: Float) = amt * 0.85f * exp(-d * d * 555.5556f)

    private fun blend(cur: Float, hist: Float, amt: Float, d: Float): Float {
        val w = temporalWeight(amt, d)
        return cur + (hist - cur) * w
    }

    @Test fun shaderConstantIsOneOverTwoSigmaSquared() {
        assertEquals(1f / (2f * 0.03f * 0.03f), 555.5556f, 0.01f)
    }

    @Test fun amountZeroPassesTheFrameThrough() {
        assertEquals(0.4f, blend(0.4f, 0.9f, 0f, 0.5f), 1e-6f)
    }

    /** A scene cut (luma jump of 0.4) must not ghost the old picture. */
    @Test fun sceneCutIsRejected() {
        val w = temporalWeight(1f, 0.4f)
        assertTrue("weight $w", w < 1e-6f)
    }

    /** A small difference (about 4 levels of 255) is treated as noise and mostly averaged. */
    @Test fun noiseSizedDifferenceIsBlended() {
        val w = temporalWeight(1f, 4f / 255f)
        assertTrue("weight $w", w > 0.7f)
    }

    @Test fun weightFallsAsMotionGrows() {
        var prev = 2f
        for (d in listOf(0f, 0.02f, 0.05f, 0.1f, 0.2f)) {
            val w = temporalWeight(1f, d)
            assertTrue(w < prev); prev = w
        }
    }

    /** Static grey with noise over 30 frames, recursive filter as the renderer does it: noise drops by more than half. */
    @Test fun staticNoiseIsReducedOverFrames() {
        val rng = java.util.Random(3)
        val amp = 0.02f
        var hist = 0.5f + rng.nextGaussian().toFloat() * amp
        var sumSq = 0.0; var sumSqIn = 0.0; val n = 200
        for (i in 0 until n) {
            val cur = 0.5f + rng.nextGaussian().toFloat() * amp
            val out = blend(cur, hist, 0.8f, 0f) // d is about 0 on average for static content
            hist = out
            sumSq += (out - 0.5f) * (out - 0.5f); sumSqIn += (cur - 0.5f) * (cur - 0.5f)
        }
        val ratio = sqrt(sumSq / n) / sqrt(sumSqIn / n)
        assertTrue("noise ratio $ratio", ratio < 0.5)
    }

    /** Moving edge: after the object moves, the history is rejected and the output equals the new frame. */
    @Test fun movedAreaFollowsTheNewFrame() {
        val out = blend(cur = 0.8f, hist = 0.2f, amt = 1f, d = 0.6f * 0.2f * 5f / 5f)
        assertEquals(0.8f, out, 0.02f)
    }

    // ---- deband ----
    private fun deband(line: FloatArray, x: Int, range: Int, amt: Float): Float {
        fun at(i: Int) = line[i.coerceIn(0, line.size - 1)]
        val c = at(x)
        var sum = c; var spread = 0f
        for (i in 1..3) {
            val o = Math.round(range * (i / 3f))
            val a = at(x + o); val b = at(x - o)
            sum += a + b
            spread = max(spread, max(abs(a - c) * 3f, abs(b - c) * 3f)) // grey: R+G+B differences are 3x
        }
        val thr = (3f + 9f * amt) / 255f
        val t = ((spread - thr) / thr).coerceIn(0f, 1f)
        val s = t * t * (3f - 2f * t) // smoothstep(thr, 2thr, spread)
        return sum / 7f + (c - sum / 7f) * s
    }

    private fun quantisedRamp(n: Int, from: Float, to: Float, levels: Int = 255) =
        FloatArray(n) { i -> Math.round((from + (to - from) * i / (n - 1)) * levels) / levels.toFloat() }

    private fun maxStep(a: FloatArray, from: Int, to: Int): Float {
        var m = 0f
        for (i in from until to) m = max(m, abs(a[i + 1] - a[i]))
        return m
    }

    /** A dark ramp quantised to 8 bits has steps of 1/255; after deband the steps shrink. */
    @Test fun bandingStepsAreSmoothed() {
        val ramp = quantisedRamp(400, 0.04f, 0.07f)
        val out = FloatArray(ramp.size) { deband(ramp, it, 24, 0.5f) }
        val before = maxStep(ramp, 30, 370)
        val after = maxStep(out, 30, 370)
        assertEquals(1f / 255f, before, 1e-4f)
        assertTrue("step $before -> $after", after < before * 0.6f)
    }

    @Test fun realEdgeIsKept() {
        val line = FloatArray(200) { if (it < 100) 0.2f else 0.5f }
        assertEquals(0.2f, deband(line, 99, 24, 1f), 1e-3f)
        assertEquals(0.5f, deband(line, 100, 24, 1f), 1e-3f)
    }

    @Test fun flatAreaIsUnchanged() {
        val line = FloatArray(100) { 0.3f }
        assertEquals(0.3f, deband(line, 50, 24, 0.5f), 1e-6f)
    }

    /** Output dither: two uniform [0,1) draws minus 1 is triangular, zero mean, within +-1 level. */
    @Test fun ditherIsTriangularAndWithinOneLevel() {
        val rng = java.util.Random(5)
        var sum = 0.0; var peak = 0f; val n = 20000
        repeat(n) {
            val d = rng.nextFloat() + rng.nextFloat() - 1f
            sum += d; peak = max(peak, abs(d))
        }
        assertEquals(0.0, sum / n, 0.02)
        assertTrue(peak <= 1f)
    }
}
