package com.neuralupscaler.app

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.system.Os
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Runs an ONNX model (float32, float16 or uint8 input and output, one RGB image in, one RGB or brightness image out)
 * with ONNX Runtime.
 * It asks for the Qualcomm QNN execution provider (Hexagon NPU) and lets ONNX Runtime run any operator the NPU can't
 * on the CPU. If QNN can't be set up at all, the model runs on the CPU. Input and output stay 8-bit at the interface
 * ([ModelRunner]); the conversion to float happens here.
 *
 * Needs fixed input dimensions (Qualcomm AI Hub exports have them). Throws IllegalArgumentException with a readable
 * reason for anything else.
 */
class OrtRunner(ctx: Context, private val modelBytes: ByteArray, useNpu: Boolean, private val modelPath: String?) : ModelRunner {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val fp16: Boolean
    private val u8: Boolean // quantised (QDQ) model with uint8 input and output, scale 1/255, zero point 0 (AI Hub w8a8 exports)
    private val inShape: LongArray

    /** Where the model runs, for the settings dialog. */
    val backend: String
    val nchw: Boolean
    val tileW: Int
    val tileH: Int
    val scale: Int
    /** Channels of the result: 3 = RGB, 1 = brightness only (NCHW); the GPU adds the colour from the model's input. */
    val outChannels: Int
    /** One line for the dialog, e.g. "ONNX float16 NCHW [1, 3, 540, 960] -> [1, 3, 1080, 1920]". */
    val description: String

    private val inElems: Int
    private var outElems = 0
    private val inFloats: FloatBuffer
    private val inHalfBytes: ByteBuffer
    private val inBytes: ByteBuffer
    private val inArray: FloatArray
    private var outArray = FloatArray(0)
    private var lastOutShape = LongArray(0) // from the latest run; declared before init, which runs the model once
    private val outputName: String

    // [runReused] has ONNX Runtime write straight into these, so a result is not copied on its way to the GPU.
    // Two, used in turn: the caller is still uploading one while the next run fills the other.
    private var pinned: List<Pair<ByteBuffer, OnnxTensor>> = emptyList()
    private var pinnedNext = 0

    // Sent with every run once [choosePowerMode] has picked the quicker NPU mode; null on the CPU.
    private var runOptions: OrtSession.RunOptions? = null
    /** What the two NPU power modes measured, for the dialogs; empty on the CPU. */
    var powerNote = ""
        private set

    @Volatile override var tWrite = 0f
    @Volatile override var tRun = 0f
    @Volatile override var tRead = 0f
    @Volatile override var tFlip = 0f

    /** From the file when we have one (AI Hub keeps weights in a .data file beside the .onnx), else from the bytes. */
    private fun openSession(opts: OrtSession.SessionOptions): OrtSession {
        try {
            return if (modelPath != null) env.createSession(modelPath, opts) else env.createSession(modelBytes, opts)
        } catch (e: ai.onnxruntime.OrtException) {
            val m = e.message ?: ""
            if (modelPath == null && m.contains("external", ignoreCase = true))
                throw IllegalArgumentException("This ONNX file keeps its weights in a separate .data file. Pick the .zip you downloaded from AI Hub instead.")
            throw e
        }
    }

    private lateinit var cacheDir: java.io.File
    private var npuUsed = false

    private fun qnnOptions() = OrtSession.SessionOptions().apply {
        addQnn(mapOf(
            "backend_path" to "libQnnHtp.so",
            "htp_performance_mode" to "high_performance",
            "enable_htp_fp16_precision" to "1",
        ))
    }

    /** Runs a second, profiled session a few times and says where the time goes (NPU or CPU, per operator). */
    fun profile(): String = try {
        val opts = if (npuUsed) qnnOptions() else OrtSession.SessionOptions()
        opts.enableProfiling(java.io.File(cacheDir, "ort_profile").absolutePath)
        openSession(opts).use { s ->
            val zeros = ByteBuffer.allocateDirect(inElems * (if (u8) 1 else if (fp16) 2 else 4)).order(ByteOrder.nativeOrder())
            val type = if (u8) OnnxJavaType.UINT8 else if (fp16) OnnxJavaType.FLOAT16 else OnnxJavaType.FLOAT
            val runs = 3
            repeat(runs) {
                zeros.rewind()
                val tensor = if (type == OnnxJavaType.FLOAT) OnnxTensor.createTensor(env, zeros.asFloatBuffer(), inShape)
                    else OnnxTensor.createTensor(env, zeros, inShape, type)
                tensor.use { t -> s.run(mapOf(inputName to t), runOptions).close() }
            }
            val file = java.io.File(s.endProfiling())
            val text = file.readText()
            file.delete()
            ProfileSummary.of(text, runs)
        }
    } catch (t: Throwable) {
        "Profiling failed: ${t.message}"
    }

    init {
        cacheDir = ctx.cacheDir
        var used = "CPU (ONNX Runtime)"
        var opened: OrtSession? = null
        if (useNpu) {
            try {
                // The Hexagon skel libraries are looked up through this path, and it is read once when the QNN library loads.
                Os.setenv("ADSP_LIBRARY_PATH", ctx.applicationInfo.nativeLibraryDir, true)
                opened = openSession(qnnOptions())
                npuUsed = true
                used = "NPU (ONNX Runtime/QNN, CPU for unsupported ops)"
            } catch (t: Throwable) {
                used = "CPU (ONNX Runtime; QNN failed: ${t.javaClass.simpleName})"
            }
        }
        session = opened ?: openSession(OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
        backend = used

        require(session.numInputs.toInt() == 1 && session.numOutputs.toInt() == 1) {
            "The ONNX model must have exactly one input and one output, got ${session.numInputs} and ${session.numOutputs}"
        }
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
        val inInfo = session.inputInfo.values.first().info as? TensorInfo
            ?: throw IllegalArgumentException("The ONNX input is not a tensor")
        val outInfo = session.outputInfo.values.first().info as? TensorInfo
            ?: throw IllegalArgumentException("The ONNX output is not a tensor")
        u8 = inInfo.type == OnnxJavaType.UINT8 && outInfo.type == OnnxJavaType.UINT8
        fp16 = when {
            u8 -> false
            inInfo.type == OnnxJavaType.FLOAT && outInfo.type == OnnxJavaType.FLOAT -> false
            inInfo.type == OnnxJavaType.FLOAT16 && outInfo.type == OnnxJavaType.FLOAT16 -> true
            else -> throw IllegalArgumentException(
                "ONNX models need float32, float16 or uint8 input and output, got ${inInfo.type} -> ${outInfo.type}.")
        }
        inShape = inInfo.shape
        require(inShape.size == 4 && inShape.all { it > 0 }) {
            "The ONNX model needs a fixed input shape, got ${inShape.toList()}. Export it with a static size (AI Hub exports are static)."
        }
        nchw = when {
            inShape[1] == 3L && inShape[3] != 3L -> true
            inShape[3] == 3L -> false
            else -> throw IllegalArgumentException("Expected an RGB image input (NCHW or NHWC), got ${inShape.toList()}")
        }
        tileH = (if (nchw) inShape[2] else inShape[1]).toInt()
        tileW = (if (nchw) inShape[3] else inShape[2]).toInt()
        inElems = tileW * tileH * 3
        inArray = FloatArray(inElems)
        inFloats = ByteBuffer.allocateDirect(inElems * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        inHalfBytes = ByteBuffer.allocateDirect(inElems * 2).order(ByteOrder.nativeOrder())
        inBytes = ByteBuffer.allocateDirect(inElems).order(ByteOrder.nativeOrder())

        // The first run also tells us the real output size (the declared one can have free dimensions) and warms the graph up.
        val probe = run(ByteArray(inElems))
        val oh: Int
        val ow: Int
        require(lastOutShape.size == 4) { "Expected a 4-D output, got ${lastOutShape.toList()}" }
        outChannels = lastOutShape[if (nchw) 1 else 3].toInt()
        require(outChannels == 3 || (nchw && outChannels == 1)) { "Output must be RGB or brightness only, got ${lastOutShape.toList()}" }
        oh = lastOutShape[if (nchw) 2 else 1].toInt()
        ow = lastOutShape[if (nchw) 3 else 2].toInt()
        require(oh % tileH == 0 && ow % tileW == 0 && oh / tileH == ow / tileW) { "Unsupported output shape ${lastOutShape.toList()}" }
        scale = oh / tileH
        check(probe.size == ow * oh * outChannels)
        description = "ONNX ${if (u8) "uint8" else if (fp16) "float16" else "float32"} ${if (nchw) "NCHW" else "NHWC"} ${inShape.toList()} -> ${lastOutShape.toList()}"
        if (u8) pinOutputs(probe.size)
        if (npuUsed) choosePowerMode()
    }

    private fun perfMode(mode: String) = OrtSession.RunOptions().apply { addRunConfigEntry("qnn.htp_perf_mode", mode) }

    /**
     * Times a few runs in "high_performance" and in "burst" and keeps the quicker (see [PowerMode]). The first run after a
     * switch is not counted. If the phone refuses the option, runs go on as before.
     */
    private fun choosePowerMode() {
        var high: OrtSession.RunOptions? = null
        var burst: OrtSession.RunOptions? = null
        try {
            val frame = ByteArray(inElems)
            fun time(options: OrtSession.RunOptions): FloatArray {
                runOptions = options
                runReused(frame)
                return FloatArray(5) {
                    val t = System.nanoTime()
                    runReused(frame)
                    (System.nanoTime() - t) / 1e6f
                }
            }
            val h = perfMode("high_performance").also { high = it }
            val b = perfMode("burst").also { burst = it }
            val highMs = time(h)
            val burstMs = time(b)
            val useBurst = PowerMode.keepBurst(highMs, burstMs)
            runOptions = if (useBurst) b else h
            (if (useBurst) h else b).close()
            powerNote = String.format(java.util.Locale.US, "burst %.1f ms, normal %.1f ms: %s used",
                PowerMode.median(burstMs), PowerMode.median(highMs), if (useBurst) "burst" else "normal")
        } catch (t: Throwable) {
            android.util.Log.w("NeuralUpscaler", "NPU power mode not switched: ${t.message}")
            runOptions = null
            high?.close()
            burst?.close()
        }
    }

    /**
     * Sets up the pinned outputs and checks both against an ordinary run on this device. If ONNX Runtime refuses them
     * or the pictures differ, [runReused] keeps using the copying path.
     */
    private fun pinOutputs(size: Int) {
        try {
            val shape = lastOutShape
            pinned = List(2) {
                val b = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
                b to OnnxTensor.createTensor(env, b, shape, OnnxJavaType.UINT8)
            }
            val test = ByteArray(inElems) { (it % 251).toByte() }
            val want = ByteBuffer.wrap(run(test))
            check(runReused(test) == want && runReused(test) == want) { "pinned outputs differ" }
        } catch (t: Throwable) {
            android.util.Log.w("NeuralUpscaler", "Pinned outputs not used: ${t.message}")
            pinned.forEach { it.second.close() }
            pinned = emptyList()
        }
    }

    override fun runReused(tile: ByteArray): ByteBuffer {
        if (pinned.isEmpty()) return ByteBuffer.wrap(run(tile))
        val t0 = System.nanoTime()
        inBytes.clear()
        inBytes.put(tile, 0, inElems)
        inBytes.rewind()
        val (buffer, output) = pinned[pinnedNext]
        OnnxTensor.createTensor(env, inBytes, inShape, OnnxJavaType.UINT8).use { tensor ->
            val t1 = System.nanoTime()
            session.run(mapOf(inputName to tensor), emptySet(), mapOf(outputName to output), runOptions).close()
            tWrite = (t1 - t0) / 1e6f
            tRun = (System.nanoTime() - t1) / 1e6f
            tRead = 0f
        }
        pinnedNext = 1 - pinnedNext
        buffer.rewind()
        return buffer
    }

    override fun run(tile: ByteArray): ByteArray {
        val t0 = System.nanoTime()
        val tensor: OnnxTensor
        if (u8) {
            // The model's own scale is 1/255 with zero point 0, which is exactly the 8-bit frame the GPU passes produce.
            inBytes.clear()
            inBytes.put(tile, 0, inElems)
            inBytes.rewind()
            tensor = OnnxTensor.createTensor(env, inBytes, inShape, OnnxJavaType.UINT8)
        } else if (fp16) {
            FloatIo.bytesToFloats(tile, inArray)
            inHalfBytes.clear()
            val s = inHalfBytes.asShortBuffer()
            for (v in inArray) s.put(FloatIo.floatToHalf(v))
            inHalfBytes.rewind()
            tensor = OnnxTensor.createTensor(env, inHalfBytes, inShape, OnnxJavaType.FLOAT16)
        } else {
            FloatIo.bytesToFloats(tile, inArray)
            inFloats.clear()
            inFloats.put(inArray)
            inFloats.rewind()
            tensor = OnnxTensor.createTensor(env, inFloats, inShape)
        }
        val t1 = System.nanoTime()
        return tensor.use {
            session.run(mapOf(inputName to tensor), runOptions).use { result ->
                val t2 = System.nanoTime()
                val out = result.get(0) as OnnxTensor
                lastOutShape = (out.info as TensorInfo).shape
                var n = 1
                for (d in lastOutShape) n *= d.toInt()
                if (u8) {
                    val bytes = ByteArray(n)
                    val bb = out.byteBuffer
                    bb.rewind()
                    bb.get(bytes, 0, n)
                    tWrite = (t1 - t0) / 1e6f
                    tRun = (t2 - t1) / 1e6f
                    tRead = (System.nanoTime() - t2) / 1e6f
                    return@use bytes
                }
                if (n != outElems) { outElems = n; outArray = FloatArray(n) }
                if (fp16) {
                    val s = out.byteBuffer.order(ByteOrder.nativeOrder()).asShortBuffer()
                    for (i in 0 until n) outArray[i] = FloatIo.halfToFloat(s.get(i))
                } else {
                    out.floatBuffer.get(outArray, 0, n)
                }
                val bytes = ByteArray(n)
                FloatIo.floatsToBytes(outArray, bytes)
                tWrite = (t1 - t0) / 1e6f
                tRun = (t2 - t1) / 1e6f
                tRead = (System.nanoTime() - t2) / 1e6f
                bytes
            }
        }
    }

    override fun close() {
        pinned.forEach { it.second.close() }
        runOptions?.close()
        try { session.close() } catch (_: Throwable) {}
    }
}
