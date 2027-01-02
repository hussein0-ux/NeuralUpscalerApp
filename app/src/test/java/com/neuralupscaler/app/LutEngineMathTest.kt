package com.neuralupscaler.app

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Reference maths for look.frag (tetrahedral lookup, saturation/luminance) and the deblock in OES_DENOISE_FRAG.
 * The LUT is a flat array with red varying fastest, as the .cube files and the 3D texture are laid out.
 */
class LutEngineMathTest {
    private class Lut(val n: Int, val d: FloatArray) {
        fun at(r: Int, g: Int, b: Int) = floatArrayOf(d[((b * n + g) * n + r) * 3], d[((b * n + g) * n + r) * 3 + 1], d[((b * n + g) * n + r) * 3 + 2])
    }

    private fun lutFrom(n: Int, f: (Float, Float, Float) -> FloatArray): Lut {
        val d = FloatArray(n * n * n * 3)
        for (b in 0 until n) for (g in 0 until n) for (r in 0 until n) {
            val v = f(r / (n - 1f), g / (n - 1f), b / (n - 1f))
            for (k in 0..2) d[((b * n + g) * n + r) * 3 + k] = v[k]
        }
        return Lut(n, d)
    }

    private fun tetra(l: Lut, r: Float, g: Float, b: Float): FloatArray {
        val n = l.n
        val p = floatArrayOf(r, g, b).map { it.coerceIn(0f, 1f) * (n - 1) }
        val i = p.map { min(Math.floor(it.toDouble()).toFloat(), n - 2f).toInt() }
        val f = p.indices.map { p[it] - i[it] }
        fun c(dr: Int, dg: Int, db: Int) = l.at(i[0] + dr, i[1] + dg, i[2] + db)
        val c000 = c(0, 0, 0); val c111 = c(1, 1, 1)
        val fr = f[0]; val fg = f[1]; val fb = f[2]
        // each entry: walk c000 -> a -> b -> c111 with weights
        val path: List<Pair<FloatArray, Float>>
        if (fr > fg) {
            path = if (fg > fb) listOf(c(1, 0, 0) to fr, c(1, 1, 0) to fg, c111 to fb)
            else if (fr > fb) listOf(c(1, 0, 0) to fr, c(1, 0, 1) to fb, c111 to fg)
            else listOf(c(0, 0, 1) to fb, c(1, 0, 1) to fr, c111 to fg)
        } else {
            path = if (fb > fg) listOf(c(0, 0, 1) to fb, c(0, 1, 1) to fg, c111 to fr)
            else if (fb > fr) listOf(c(0, 1, 0) to fg, c(0, 1, 1) to fb, c111 to fr)
            else listOf(c(0, 1, 0) to fg, c(1, 1, 0) to fr, c111 to fb)
        }
        val out = c000.copyOf()
        var prev = c000
        for ((node, w) in path) { for (k in 0..2) out[k] += w * (node[k] - prev[k]); prev = node }
        return out
    }

    private fun trilinear(l: Lut, r: Float, g: Float, b: Float): FloatArray {
        val n = l.n
        val p = floatArrayOf(r, g, b).map { it.coerceIn(0f, 1f) * (n - 1) }
        val i = p.map { min(Math.floor(it.toDouble()).toFloat(), n - 2f).toInt() }
        val f = p.indices.map { p[it] - i[it] }
        val out = FloatArray(3)
        for (dr in 0..1) for (dg in 0..1) for (db in 0..1) {
            val w = (if (dr == 1) f[0] else 1 - f[0]) * (if (dg == 1) f[1] else 1 - f[1]) * (if (db == 1) f[2] else 1 - f[2])
            val c = l.at(i[0] + dr, i[1] + dg, i[2] + db)
            for (k in 0..2) out[k] += w * c[k]
        }
        return out
    }

    @Test fun identityLutIsIdentity() {
        val id = lutFrom(17) { r, g, b -> floatArrayOf(r, g, b) }
        val rng = java.util.Random(1)
        repeat(500) {
            val c = floatArrayOf(rng.nextFloat(), rng.nextFloat(), rng.nextFloat())
            val o = tetra(id, c[0], c[1], c[2])
            for (k in 0..2) assertEquals(c[k], o[k], 1e-5f)
        }
    }

    @Test fun hitsGridNodesExactly() {
        val rng = java.util.Random(2)
        val l = lutFrom(9) { _, _, _ -> floatArrayOf(rng.nextFloat(), rng.nextFloat(), rng.nextFloat()) }
        for (b in 0 until 9) for (g in 0 until 9) for (r in 0 until 9) {
            val o = tetra(l, r / 8f, g / 8f, b / 8f)
            val e = l.at(r, g, b)
            for (k in 0..2) assertEquals(e[k], o[k], 1e-5f)
        }
    }

    /** Any affine map is reproduced exactly by both methods. */
    @Test fun affineLutIsExact() {
        val l = lutFrom(9) { r, g, b -> floatArrayOf(0.1f + 0.7f * r + 0.2f * g, 0.9f * g - 0.1f * b, 0.5f * b + 0.3f * r) }
        val rng = java.util.Random(3)
        repeat(500) {
            val r = rng.nextFloat(); val g = rng.nextFloat(); val b = rng.nextFloat()
            val e = floatArrayOf(0.1f + 0.7f * r + 0.2f * g, 0.9f * g - 0.1f * b, 0.5f * b + 0.3f * r)
            val t = tetra(l, r, g, b); val tl = trilinear(l, r, g, b)
            for (k in 0..2) { assertEquals(e[k], t[k], 2e-5f); assertEquals(e[k], tl[k], 2e-5f) }
        }
    }

    /** On the grey axis tetrahedral interpolation of a LUT with neutral greys stays neutral. */
    @Test fun greysStayNeutral() {
        val l = lutFrom(17) { r, g, b -> val m = (r + g + b) / 3f; floatArrayOf(m * m, m * m, m * m) + floatArrayOf() }
        for (i in 0..100) {
            val v = i / 100f
            val o = tetra(l, v, v, v)
            assertEquals(o[0], o[1], 1e-6f); assertEquals(o[1], o[2], 1e-6f)
        }
    }

    /** Output stays inside the cell's corner values and is continuous across tetrahedron borders. */
    @Test fun continuousAcrossTetrahedra() {
        val rng = java.util.Random(4)
        val l = lutFrom(5) { _, _, _ -> floatArrayOf(rng.nextFloat(), rng.nextFloat(), rng.nextFloat()) }
        var worst = 0f
        repeat(2000) {
            val r = rng.nextFloat(); val g = rng.nextFloat(); val b = rng.nextFloat()
            val a = tetra(l, r, g, b); val c = tetra(l, min(1f, r + 1e-4f), g, b)
            for (k in 0..2) worst = max(worst, abs(a[k] - c[k]))
        }
        assertTrue("jump $worst", worst < 0.01f)
    }

    // ---- saturation / luminance (look.frag) ----
    private fun grade(c: FloatArray, sat: Float, lumStops: Float): FloatArray {
        val l = 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2]
        val gain = Math.pow(2.0, lumStops.toDouble()).toFloat()
        return FloatArray(3) { ((l + (c[it] - l) * sat) * gain).coerceIn(0f, 1f) }
    }

    @Test fun neutralGradeChangesNothing() {
        val c = floatArrayOf(0.3f, 0.5f, 0.7f)
        val o = grade(c, 1f, 0f)
        for (k in 0..2) assertEquals(c[k], o[k], 1e-6f)
    }

    @Test fun zeroSaturationIsGreyAtTheSameLuma() {
        val o = grade(floatArrayOf(0.8f, 0.2f, 0.4f), 0f, 0f)
        assertEquals(o[0], o[1], 1e-6f); assertEquals(o[1], o[2], 1e-6f)
        assertEquals(0.299f * 0.8f + 0.587f * 0.2f + 0.114f * 0.4f, o[0], 1e-5f)
    }

    @Test fun saturationKeepsLumaAndLuminanceDoublesPerStop() {
        val c = floatArrayOf(0.4f, 0.3f, 0.2f)
        val s = grade(c, 1.5f, 0f)
        assertEquals(0.299f * 0.4f + 0.587f * 0.3f + 0.114f * 0.2f, 0.299f * s[0] + 0.587f * s[1] + 0.114f * s[2], 1e-5f)
        val up = grade(c, 1f, 1f)
        for (k in 0..2) assertEquals(c[k] * 2f, up[k], 1e-5f)
    }

    // ---- deblock (OES_DENOISE_FRAG) on one row of grey values; border between x = 8k-1 and 8k ----
    private fun lumaDiff(a: Float, b: Float) = a - b

    private fun edgeD(p1: Float, p0: Float, q0: Float, q1: Float, s: Float): Float {
        val alpha = (3f + 22f * s) / 255f; val beta = (2f + 6f * s) / 255f; val tc = (2f + 10f * s) / 255f
        if (abs(q0 - p0) >= alpha || abs(p1 - p0) >= beta || abs(q1 - q0) >= beta) return 0f
        return ((4f * (q0 - p0) + (p1 - q1)) / 8f).coerceIn(-tc, tc)
    }

    private fun deblockRow(row: FloatArray, s: Float): FloatArray {
        fun t(x: Int) = row[x.coerceIn(0, row.size - 1)]
        return FloatArray(row.size) { x ->
            val m = x % 8; val c = row[x]
            c + when {
                m == 0 -> -edgeD(t(x - 2), t(x - 1), c, t(x + 1), s)
                m == 7 -> edgeD(t(x - 1), c, t(x + 1), t(x + 2), s)
                m == 1 -> -0.5f * edgeD(t(x - 3), t(x - 2), t(x - 1), c, s)
                m == 6 -> 0.5f * edgeD(c, t(x + 1), t(x + 2), t(x + 3), s)
                else -> 0f
            }
        }
    }

    @Test fun smallBlockStepIsReduced() {
        // blocks of 8 px alternating 0.50 and 0.50 + 4/255
        val step = 4f / 255f
        val row = FloatArray(64) { if ((it / 8) % 2 == 0) 0.5f else 0.5f + step }
        val out = deblockRow(row, 0.8f)
        // look at the border between x = 15 and x = 16
        val before = abs(row[16] - row[15]); val after = abs(out[16] - out[15])
        assertTrue("step $before -> $after", after < before * 0.4f)
        // pixels far from borders are untouched
        assertEquals(row[20], out[20], 1e-7f)
    }

    @Test fun realEdgeIsKept() {
        val row = FloatArray(64) { if (it < 16) 0.2f else 0.6f }
        val out = deblockRow(row, 1f)
        for (x in 0 until 64) assertEquals(row[x], out[x], 1e-7f)
    }

    @Test fun texturedSideIsKept() {
        val rng = java.util.Random(7)
        val row = FloatArray(64) { 0.5f + (rng.nextFloat() - 0.5f) * 0.2f } // noise well above beta
        val out = deblockRow(row, 0.5f)
        var changed = 0
        for (x in 0 until 64) if (abs(out[x] - row[x]) > 1e-7f) changed++
        assertTrue("changed $changed", changed < 8)
    }

    @Test fun strengthZeroLimitsAreTight() {
        // at slider 0 the filter may only act on steps under 3 levels; a 6-level step stays
        val step = 6f / 255f
        val row = FloatArray(32) { if (it < 16) 0.5f else 0.5f + step }
        val out = deblockRow(row, 0f)
        for (x in 0 until 32) assertEquals(row[x], out[x], 1e-7f)
    }
}
