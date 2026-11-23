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
 * Runs an ONNX model (float32 or float16 input and output, one RGB image in, one RGB image out) with ONNX Runtime.
 * It asks for the Qualcomm QNN execution provider (Hexagon NPU) and lets ONNX Runtime run any operator the NPU can't
 * on the CPU. If QNN can't be set up at all, the model runs on the CPU. Input and output stay 8-bit at the interface
 * ([ModelRunner]); the conversion to float happens here.
 *
 * Needs fixed input dimensions (Qualcomm AI Hub exports have them). Throws IllegalArgumentException with a readable
 * reason for anything else.
 */
class OrtRunner(ctx: Context, modelBytes: ByteArray, useNpu: Boolean) : ModelRunner {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val fp16: Boolean
    private val inShape: LongArray

    /** Where the model runs, for the settings dialog. */
    val backend: String
    val nchw: Boolean
    val tileW: Int
    val tileH: Int
    val scale: Int
    /** One line for the dialog, e.g. "ONNX float16 NCHW [1, 3, 540, 960] -> [1, 3, 1080, 1920]". */
    val description: String

    private val inElems: Int
    private var outElems = 0
    private val inFloats: FloatBuffer
    private val inHalfBytes: ByteBuffer
    private val inArray: FloatArray
    private var outArray = FloatArray(0)
    private var lastOutShape = LongArray(0) // from the latest run; declared before init, which runs the model once

    @Volatile override var tWrite = 0f
    @Volatile override var tRun = 0f
    @Volatile override var tRead = 0f
    @Volatile override var tFlip = 0f

    init {
        var used = "CPU (ONNX Runtime)"
        var opened: OrtSession? = null
        if (useNpu) {
            try {
                // The Hexagon skel libraries are looked up through this path, and it is read once when the QNN library loads.
                Os.setenv("ADSP_LIBRARY_PATH", ctx.applicationInfo.nativeLibraryDir, true)
                val opts = OrtSession.SessionOptions()
                opts.addQnn(mapOf(
                    "backend_path" to "libQnnHtp.so",
                    "htp_performance_mode" to "high_performance",
                    "enable_htp_fp16_precision" to "1",
                ))
                opened = env.createSession(modelBytes, opts)
                used = "NPU (ONNX Runtime/QNN, CPU for unsupported ops)"
            } catch (t: Throwable) {
                used = "CPU (ONNX Runtime; QNN failed: ${t.javaClass.simpleName})"
            }
        }
        session = opened ?: env.createSession(modelBytes, OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) })
        backend = used

        require(session.numInputs.toInt() == 1 && session.numOutputs.toInt() == 1) {
            "The ONNX model must have exactly one input and one output, got ${session.numInputs} and ${session.numOutputs}"
        }
        inputName = session.inputNames.first()
        val inInfo = session.inputInfo.values.first().info as? TensorInfo
            ?: throw IllegalArgumentException("The ONNX input is not a tensor")
        val outInfo = session.outputInfo.values.first().info as? TensorInfo
            ?: throw IllegalArgumentException("The ONNX output is not a tensor")
        fp16 = when {
            inInfo.type == OnnxJavaType.FLOAT && outInfo.type == OnnxJavaType.FLOAT -> false
            inInfo.type == OnnxJavaType.FLOAT16 && outInfo.type == OnnxJavaType.FLOAT16 -> true
            else -> throw IllegalArgumentException(
                "ONNX models need float32 or float16 input and output, got ${inInfo.type} -> ${outInfo.type}. " +
                    "Quantised-input ONNX files don't carry their scale in a form this app can read; use the .tflite export instead.")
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

        // The first run also tells us the real output size (the declared one can have free dimensions) and warms the graph up.
        val probe = run(ByteArray(inElems))
        val oh: Int
        val ow: Int
        require(lastOutShape.size == 4) { "Expected a 4-D output, got ${lastOutShape.toList()}" }
        if (nchw) { require(lastOutShape[1] == 3L) { "Output must be RGB, got ${lastOutShape.toList()}" }; oh = lastOutShape[2].toInt(); ow = lastOutShape[3].toInt() }
        else { require(lastOutShape[3] == 3L) { "Output must be RGB, got ${lastOutShape.toList()}" }; oh = lastOutShape[1].toInt(); ow = lastOutShape[2].toInt() }
        require(oh % tileH == 0 && ow % tileW == 0 && oh / tileH == ow / tileW) { "Unsupported output shape ${lastOutShape.toList()}" }
        scale = oh / tileH
        check(probe.size == ow * oh * 3)
        description = "ONNX ${if (fp16) "float16" else "float32"} ${if (nchw) "NCHW" else "NHWC"} ${inShape.toList()} -> ${lastOutShape.toList()}"
    }

    override fun run(tile: ByteArray): ByteArray {
        val t0 = System.nanoTime()
        FloatIo.bytesToFloats(tile, inArray)
        val tensor: OnnxTensor
        if (fp16) {
            inHalfBytes.clear()
            val s = inHalfBytes.asShortBuffer()
            for (v in inArray) s.put(FloatIo.floatToHalf(v))
            inHalfBytes.rewind()
            tensor = OnnxTensor.createTensor(env, inHalfBytes, inShape, OnnxJavaType.FLOAT16)
        } else {
            inFloats.clear()
            inFloats.put(inArray)
            inFloats.rewind()
            tensor = OnnxTensor.createTensor(env, inFloats, inShape)
        }
        val t1 = System.nanoTime()
        return tensor.use {
            session.run(mapOf(inputName to tensor)).use { result ->
                val t2 = System.nanoTime()
                val out = result.get(0) as OnnxTensor
                lastOutShape = (out.info as TensorInfo).shape
                var n = 1
                for (d in lastOutShape) n *= d.toInt()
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
        try { session.close() } catch (_: Throwable) {}
    }
}
