package com.neuralupscaler.app

import kotlin.math.abs
import kotlin.math.exp
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Reference maths for the motion-searched temporal blend in UpscaleRenderer.OES_DENOISE_FRAG, in one dimension
 * (the shader does the same with a 5-tap cross and a 3x3 offset grid):
 *  - candidates: history offsets 0 and +-STEP; offset 0 wins unless another is cheaper by PENALTY
 *  - cost: summed absolute luma difference over the patch (centre, +1, -1)
 *  - weight: amt * 0.85 * exp(-d^2 * 1111.1111) * (1 - smoothstep(0.10, 0.25, sad)), d = mean patch difference
 */
class TemporalMotionTest {
    private val STEP = 2
    private val PENALTY = 0.04f

    private fun smoothstep(a: Float, b: Float, x: Float): Float {
        val t = ((x - a) / (b - a)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun at(l: FloatArray, i: Int) = l[i.coerceIn(0, l.size - 1)]
    private fun sad(cur: FloatArray, hist: FloatArray, x: Int, hx: Int) =
        abs(at(hist, hx) - at(cur, x)) + abs(at(hist, hx + 1) - at(cur, x + 1)) + abs(at(hist, hx - 1) - at(cur, x - 1))

    /** Returns (chosen history x, sad at that offset). */
    private fun search(cur: FloatArray, hist: FloatArray, x: Int): Pair<Int, Float> {
        var best = x
        var sadBest = sad(cur, hist, x, x)
        var cost = sadBest
        for (o in intArrayOf(-STEP, STEP)) {
            val a = sad(cur, hist, x, x + o)
            if (a + PENALTY < cost) { cost = a + PENALTY; sadBest = a; best = x + o }
        }
        return best to sadBest
    }

    private fun weight(amt: Float, cur: FloatArray, hist: FloatArray, x: Int, hx: Int, sad: Float): Float {
        val cm = at(cur, x) + at(cur, x + 1) + at(cur, x - 1)
        val hm = at(hist, hx) + at(hist, hx + 1) + at(hist, hx - 1)
        val d = (cm - hm) * (1f / 3f)
        return amt * 0.85f * exp(-d * d * 1111.1111f) * (1f - smoothstep(0.10f, 0.25f, sad))
    }

    private fun edge(n: Int, at: Int, lo: Float = 0.2f, hi: Float = 0.8f) = FloatArray(n) { if (it < at) lo else hi }

    @Test fun staticContentKeepsOffsetZero() {
        val f = edge(40, 20)
        for (x in 5..35) assertEquals(x, search(f, f, x).first)
    }

    @Test fun twoPixelMotionIsFollowed() {
        val hist = edge(40, 20)
        val cur = edge(40, 22) // the edge moved right by 2
        val (hx, s) = search(cur, hist, 22)
        assertEquals(20, hx)
        assertEquals(0f, s, 1e-6f)
        assertTrue(weight(1f, cur, hist, 22, hx, s) > 0.8f)
    }

    @Test fun withoutTheSearchTheSameMotionIsRejected() {
        val hist = edge(40, 20)
        val cur = edge(40, 22)
        val s = sad(cur, hist, 22, 22)
        assertTrue(weight(1f, cur, hist, 22, 22, s) < 0.05f)
    }

    @Test fun misalignedEdgeGetsNoWeight() {
        // one pixel of motion: not on the candidate grid, so the patch still disagrees and the blend must not blur the edge
        val hist = edge(40, 20)
        val cur = edge(40, 21)
        val (hx, s) = search(cur, hist, 20)
        assertTrue(weight(1f, cur, hist, 20, hx, s) < 0.1f)
    }

    @Test fun flatNoiseDoesNotChaseNoise() {
        val rnd = Random(7)
        val hist = FloatArray(200) { 0.5f + (rnd.nextFloat() - 0.5f) * 0.04f }
        val cur = FloatArray(200) { 0.5f + (rnd.nextFloat() - 0.5f) * 0.04f }
        var moved = 0
        for (x in 5..194) if (search(cur, hist, x).first != x) moved++
        assertTrue("moved on $moved of 190 flat pixels", moved < 19) // < 10%
    }

    @Test fun sceneCutIsRejected() {
        val hist = FloatArray(40) { 0.1f }
        val cur = FloatArray(40) { 0.9f }
        val (hx, s) = search(cur, hist, 20)
        assertEquals(0f, weight(1f, cur, hist, 20, hx, s), 1e-4f)
    }

    @Test fun amountScalesTheWeight() {
        val f = edge(40, 20)
        val s = sad(f, f, 10, 10)
        assertEquals(0.5f * 0.85f, weight(0.5f, f, f, 10, 10, s), 1e-5f)
    }
}
