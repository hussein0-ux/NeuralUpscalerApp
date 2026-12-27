package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.util.HashMap;
import java.util.Map;
import org.junit.Test;

public class LookSettingsTest {
    @Test public void emptyPrefsChangeNothing() {
        LookSettings s = LookSettings.from(new HashMap<>());
        assertNull(s.lutA);
        assertNull(s.lutB);
        assertEquals(1f, s.lut, 1e-6f);
        assertEquals(1f, s.saturation, 1e-6f);
        assertEquals(0f, s.luminance, 1e-6f);
        assertEquals(0f, s.cas + s.clarity + s.vibrance + s.grain + s.deband, 1e-6f);
        assertEquals(0.8f, s.sharp, 1e-6f);
    }

    @Test public void savedValuesUseThePlayersScales() {
        Map<String, Object> p = new HashMap<>();
        p.put("lutKeyA", "asset:hyperreal_rec709_33.cube");
        p.put("lutKeyB", "");
        p.put("lutPct", 50);
        p.put("satPct", 100);
        p.put("lumPct", 0);
        p.put("casPct", 40);
        p.put("sharp", 50);
        LookSettings s = LookSettings.from(p);
        assertEquals("asset:hyperreal_rec709_33.cube", s.lutA);
        assertNull(s.lutB);
        assertEquals(0.5f, s.lut, 1e-6f);
        assertEquals(2f, s.saturation, 1e-6f);
        assertEquals(-1f, s.luminance, 1e-6f);
        assertEquals(0.4f, s.cas, 1e-6f);
        assertEquals(0.5f, s.sharp, 1e-6f);
    }

    @Test public void effectSlidersAreReadInShaderOrder() {
        assertArrayEquals(new float[6], LookSettings.from(new HashMap<>()).fx, 1e-6f);
        Map<String, Object> p = new HashMap<>();
        p.put("bloomPct", 10);
        p.put("rainPct", 20);
        p.put("fogPct", 30);
        p.put("reliefPct", 40);
        p.put("glossPct", 50);
        p.put("reflectPct", 60);
        assertArrayEquals(new float[]{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, LookSettings.from(p).fx, 1e-6f);
    }
}
