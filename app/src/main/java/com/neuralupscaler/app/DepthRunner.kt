package com.neuralupscaler.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.system.Os
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Depth Anything on the Hexagon NPU, at most 8 times a second, on its own thread. CPU fallback is disabled: if the NPU
 * cannot take the whole graph, depth stays paused and [status] says why.
 * [onDepth] is called on the depth thread.
 */
class DepthRunner(context: Context, private val onDepth: (FloatArray, Int, Int) -> Unit) {
    private val appContext = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor { Thread(it, "depth") }
    private val busy = AtomicBoolean(false)
    private val generation = AtomicInteger(0) // bumped on every cut
    private var session: OrtSession? = null
    private var smoothedGeneration = 0
    private var lastAcceptedNs = 0L // only touched by the caller of wantsFrame and submit
    private val smoother = DepthSmoother(DepthInput.WIDTH * DepthInput.HEIGHT, BLEND_WEIGHT)
    private val input = FloatArray(DepthInput.LENGTH)
    private val inputBuffer = ByteBuffer.allocateDirect(DepthInput.LENGTH * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val raw = FloatArray(DepthInput.WIDTH * DepthInput.HEIGHT)

    @Volatile var status = "Depth: loading"
        private set
    @Volatile private var ready = false
    @Volatile private var closed = false

    init {
        executor.execute { open() }
    }

    /** Ask before reading pixels back, so no readback is wasted. */
    fun wantsFrame(nowNs: Long): Boolean = ready && !busy.get() && nowNs - lastAcceptedNs >= INTERVAL_NS

    /** [rgba] is DepthInput.WIDTH x HEIGHT, top row first, and must not be changed by the caller afterwards. */
    @Synchronized
    fun submit(rgba: ByteArray, nowNs: Long) {
        if (closed || !wantsFrame(nowNs) || !busy.compareAndSet(false, true)) return
        lastAcceptedNs = nowNs
        val frameGeneration = generation.get()
        executor.execute {
            try {
                infer(rgba, frameGeneration)
            } catch (t: Throwable) {
                ready = false
                status = "Depth: paused, inference failed: ${t.message}"
            } finally {
                busy.set(false)
            }
        }
    }

    /** Drops the history and any result still being computed from before the cut. */
    fun onCut() {
        generation.incrementAndGet()
    }

    @Synchronized
    fun close() {
        if (closed) return
        closed = true
        ready = false
        executor.execute { session?.close() }
        executor.shutdown()
    }

    private fun open() {
        try {
            val path = copyModel().absolutePath
            Os.setenv("ADSP_LIBRARY_PATH", appContext.applicationInfo.nativeLibraryDir, true)
            val options = OrtSession.SessionOptions()
            options.addConfigEntry("session.disable_cpu_ep_fallback", "1")
            options.addQnn(mapOf(
                "backend_path" to "libQnnHtp.so",
                "htp_performance_mode" to "high_performance",
                "enable_htp_fp16_precision" to "1",
            ))
            val opened = OrtEnvironment.getEnvironment().createSession(path, options)
            val shape = (opened.inputInfo.values.first().info as TensorInfo).shape
            if (!shape.contentEquals(SHAPE)) {
                opened.close()
                status = "Depth: paused, model not converted (input ${shape.toList()}). Use the GitHub Actions APK."
                return
            }
            session = opened
            status = "Depth: NPU (whole graph)"
            ready = true
        } catch (t: Throwable) {
            status = "Depth: paused, NPU did not take the graph: ${t.message}"
        }
    }

    /** ONNX Runtime needs a file path. The name changes with every app install, so an updated model is copied again. */
    private fun copyModel(): File {
        val installed = appContext.packageManager.getPackageInfo(appContext.packageName, 0).lastUpdateTime
        val target = File(appContext.filesDir, "depth-$installed.onnx")
        if (target.exists()) return target
        appContext.filesDir.listFiles { file -> file.name.startsWith("depth-") }?.forEach { it.delete() }
        val partial = File(appContext.filesDir, "depth-partial")
        appContext.assets.open(ASSET).use { source -> partial.outputStream().use { source.copyTo(it) } }
        check(partial.renameTo(target)) { "could not store the depth model" }
        return target
    }

    private fun infer(rgba: ByteArray, frameGeneration: Int) {
        val active = session ?: return
        val startNs = System.nanoTime()
        DepthInput.fromRgba(rgba, input)
        inputBuffer.clear()
        inputBuffer.put(input)
        inputBuffer.rewind()
        OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), inputBuffer, SHAPE).use { tensor ->
            active.run(mapOf(active.inputNames.first() to tensor)).use { result ->
                (result.get(0) as OnnxTensor).floatBuffer.get(raw)
            }
        }
        status = "Depth: NPU (whole graph), %.0f ms".format((System.nanoTime() - startNs) / 1e6)
        if (frameGeneration != generation.get()) return
        if (smoothedGeneration != frameGeneration) {
            smoother.reset()
            smoothedGeneration = frameGeneration
        }
        onDepth(smoother.addFloats(raw), DepthInput.WIDTH, DepthInput.HEIGHT)
    }

    private companion object {
        const val ASSET = "models/Depth-Anything-V2.onnx"
        const val INTERVAL_NS = 125_000_000L
        const val BLEND_WEIGHT = 0.5f
        val SHAPE = longArrayOf(1, 3, DepthInput.HEIGHT.toLong(), DepthInput.WIDTH.toLong())
    }
}
