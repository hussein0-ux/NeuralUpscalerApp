package com.neuralupscaler.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Mirrors the skin-likelihood term in look.frag (BT.601 Cb/Cr box with soft edges and a luma window). */
class SkinMaskTest {
    private fun ss(a: Float, b: Float, x: Float): Float { val t = ((x - a) / (b - a)).coerceIn(0f, 1f); return t * t * (3f - 2f * t) }

    private fun skin(r: Float, g: Float, b: Float): Float {
        val y = 0.299f * r + 0.587f * g + 0.114f * b
        val cb = 0.5f + (-0.168736f * r - 0.331264f * g + 0.5f * b)
        val cr = 0.5f + (0.5f * r - 0.418688f * g - 0.081312f * b)
        return ss(0.28f, 0.31f, cb) * (1f - ss(0.49f, 0.52f, cb)) * ss(0.50f, 0.53f, cr) * (1f - ss(0.66f, 0.70f, cr)) *
            ss(0.08f, 0.20f, y) * (1f - ss(0.85f, 0.95f, y))
    }

    @Test fun lightSkinIsSkin() = assertEquals(1f, skin(0.85f, 0.65f, 0.55f), 0.01f)
    @Test fun midSkinIsSkin() = assertEquals(1f, skin(0.70f, 0.50f, 0.40f), 0.01f)
    @Test fun darkSkinIsSkin() = assertTrue(skin(0.40f, 0.27f, 0.20f) > 0.9f)
    @Test fun skyIsNotSkin() = assertEquals(0f, skin(0.30f, 0.50f, 0.90f), 1e-4f)
    @Test fun grassIsNotSkin() = assertEquals(0f, skin(0.20f, 0.60f, 0.20f), 1e-4f)
    @Test fun neutralGreyIsNotSkin() { for (v in listOf(0.1f, 0.5f, 0.8f)) assertEquals(0f, skin(v, v, v), 1e-4f) }
    @Test fun whiteAndBlackAreNotSkin() { assertEquals(0f, skin(1f, 1f, 1f), 1e-4f); assertEquals(0f, skin(0f, 0f, 0f), 1e-4f) }
}
