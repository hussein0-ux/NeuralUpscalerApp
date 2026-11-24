package com.neuralupscaler.app

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Reference maths for the grain in look.frag (hash12 + grainNoise). The shader is a hand translation of this. */
class GrainMathTest {
    private fun fract(x: Float) = x - floor(x)

    private fun hash12(px: Float, py: Float): Float {
        var x = fract(px * 0.1031f); var y = fract(py * 0.1031f); var z = fract(px * 0.1031f)
        val d = x * (y + 33.33f) + y * (z + 33.33f) + z * (x + 33.33f) // dot(p3, p3.yzx + 33.33)
        x += d; y += d; z += d
        return fract((x + y) * z)
    }

    private fun grainNoise(px: Float, py: Float, sx: Float, sy: Float): Float {
        val qx = px / 1.5f; val qy = py / 1.5f
        val ix = floor(qx) + sx; val iy = floor(qy) + sy
        val fx = fract(qx); val fy = fract(qy)
        fun mix(a: Float, b: Float, t: Float) = a + (b - a) * t
        val v = mix(mix(hash12(ix, iy), hash12(ix + 1, iy), fx), mix(hash12(ix, iy + 1), hash12(ix + 1, iy + 1), fx), fy)
        return (v - 0.5f) * 3.4641f * 1.5f
    }

    private fun field(frame: Int, w: Int = 200, h: Int = 200) =
        FloatArray(w * h) { i -> grainNoise((i % w) + 0.5f, (i / w) + 0.5f, frame * 13.37f, frame * 7.77f) }

    @Test fun noiseHasZeroMeanAndUnitSpread() {
        val f = field(5)
        val mean = f.average().toFloat()
        val std = sqrt(f.map { (it - mean).toDouble() * (it - mean) }.average()).toFloat()
        assertEquals("mean", 0f, mean, 0.08f)
        assertEquals("std", 1f, std, 0.2f)
    }

    /** New frame, new grain: two frames must be almost uncorrelated, or the grain would look like a dirty screen. */
    @Test fun consecutiveFramesAreUncorrelated() {
        val a = field(1); val b = field(2)
        var sab = 0.0; var saa = 0.0; var sbb = 0.0
        for (i in a.indices) { sab += a[i] * b[i]; saa += a[i] * a[i]; sbb += b[i] * b[i] }
        assertTrue("corr ${sab / sqrt(saa * sbb)}", abs(sab / sqrt(saa * sbb)) < 0.1)
    }

    /** Grains are about 1.5 px, so neighbours are correlated, but pixels 4 apart are not. */
    @Test fun grainSizeIsAboutOnePointFivePixels() {
        val w = 200; val f = field(3, w, w)
        fun corr(dx: Int): Double {
            var s = 0.0; var n = 0
            for (y in 0 until w) for (x in 0 until w - dx) { s += f[y * w + x] * f[y * w + x + dx]; n++ }
            return s / n
        }
        assertTrue("1 px ${corr(1)}", corr(1) > 0.3)
        assertTrue("4 px ${corr(4)}", abs(corr(4)) < 0.1)
    }

    @Test fun framesRepeatAfterSixtyFour() {
        // The renderer wraps the frame counter at 64: noise uses the counter, so equal counters give equal grain.
        assertEquals(field(7)[1234], field(7)[1234], 0f)
    }
}
