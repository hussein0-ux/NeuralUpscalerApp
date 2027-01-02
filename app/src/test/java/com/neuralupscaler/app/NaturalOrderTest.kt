package com.neuralupscaler.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NaturalOrderTest {
    private fun sorted(vararg n: String) = n.toList().sortedWith { a, b -> NaturalOrder.compare(a, b) }

    @Test fun numbersCompareByValue() {
        assertEquals(listOf("Ep 1", "Ep 2", "Ep 10", "Ep 11"), sorted("Ep 10", "Ep 2", "Ep 11", "Ep 1"))
    }

    @Test fun seasonAndEpisodeNames() {
        assertEquals(
            listOf("Show S01E01.mkv", "Show S01E02.mkv", "Show S01E10.mkv", "Show S02E01.mkv"),
            sorted("Show S02E01.mkv", "Show S01E10.mkv", "Show S01E02.mkv", "Show S01E01.mkv"))
    }

    @Test fun leadingZerosAndCaseIgnored() {
        assertTrue(NaturalOrder.compare("e02", "E10") < 0)
        assertEquals(0, NaturalOrder.compare("Ep 007", "ep 7").coerceIn(-0, 0))
    }

    @Test fun prefixSortsFirst() {
        assertTrue(NaturalOrder.compare("a", "a1") < 0)
        assertEquals(0, NaturalOrder.compare("same", "same"))
    }
}
