package com.neuralupscaler.app;

import static org.junit.Assert.*;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import org.junit.Test;

/**
 * GLSurfaceView has no GL thread until setRenderer, and the renderer's setters call requestRender, so calling one first
 * is a NullPointerException. OverlayService needs a device to run, so this checks the order in its source.
 */
public class OverlayStartOrderTest {
    /** A SurfaceTexture fed by a virtual display stays 1x1 unless it is given a size. */
    @Test public void captureBufferIsGivenTheCaptureSize() throws Exception {
        assertTrue(read("OverlayService.java").contains("renderer.setCaptureSize(captureW, captureH)"));
        assertTrue(read("UpscaleRenderer.java").contains("surfaceTexture.setDefaultBufferSize("));
    }

    private static String read(String name) throws Exception {
        String path = "src/main/java/com/neuralupscaler/app/" + name;
        File file = new File(path).isFile() ? new File(path) : new File("app/" + path);
        return new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
    }

    @Test public void rendererIsAttachedBeforeAnythingAsksForARender() throws Exception {
        String source = read("OverlayService.java");
        int attach = source.indexOf("glView.setRenderer(renderer)");
        assertTrue(attach > 0);
        for (String call : new String[]{"renderer.setCaptureSize(", "renderer.setMode(", "renderer.setSharpness(", "glView.setRenderMode("}) {
            assertTrue(call + " runs before setRenderer", source.indexOf(call) > attach);
        }
    }
}
