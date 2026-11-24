package com.neuralupscaler.app

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class CubeLutTest {
    private val tiny = """
        TITLE "tiny"
        LUT_3D_SIZE 2
        0 0 0
        1 0 0
        0 1 0
        1 1 0
        0 0 1
        1 0 1
        0 1 1
        1 1 1
    """.trimIndent()

    @Test fun parsesSizeAndRedFastestOrder() {
        val lut = parseCube(tiny)
        assertEquals(2, lut.size)
        assertEquals(24, lut.rgb.size)
        assertEquals(1f, lut.rgb[3], 0f) // second entry: red = 1
        assertEquals(1f, lut.rgb[7], 0f) // third entry: green = 1
    }

    @Test fun normalisesByDomain() {
        val lut = parseCube(tiny.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2"))
        assertEquals(0.5f, lut.rgb[3], 0f)
    }

    @Test fun rejectsOneDimensionalAndShortFiles() {
        try { parseCube("LUT_1D_SIZE 4\n0 0 0"); fail() } catch (e: IllegalArgumentException) { }
        try { parseCube("LUT_3D_SIZE 2\n0 0 0"); fail() } catch (e: IllegalArgumentException) { }
    }

    /** Every LUT the renderer offers must be a readable 33^3 cube with values in 0..1, and the UI needs a label for each. */
    @Test fun everyOfferedLutParses() {
        val names = listOf(
            "hyperreal_rec709_33.cube", "hyperreal_punchy_rec709_33.cube",
            "hyperreal_applelog_33.cube", "hyperreal_punchy_applelog_33.cube",
        )
        for (name in names) {
            val lut = parseCube(File("src/main/assets/$name").readText())
            assertEquals(33, lut.size)
            assertEquals(33 * 33 * 33 * 3, lut.rgb.size)
            assertTrue(name, lut.rgb.all { it in 0f..1f })
        }
    }
}
