package com.neuralupscaler.app

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/**
 * GFPGAN on the Hexagon NPU: one 512x512 face in (RGB planes, -1..1), one restored face out. Float32 tensors.
 * Compiling the 400 MB model takes about 17 s on a Galaxy S24 Ultra, so construct this off the main thread.
 */
class FaceNet(ctx: Context, modelFile: File) : AutoCloseable {
    private val env: Environment
    private val model: CompiledModel
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>

    init {
        env = Environment.create(BuiltinNpuAcceleratorProvider(ctx))
        val options = CompiledModel.Options(Accelerator.NPU).apply {
            qualcommOptions = CompiledModel.QualcommOptions(
                htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE
            )
        }
        model = CompiledModel.create(modelFile.absolutePath, options, env)
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
    }

    /** Runs one face. [input] and [output] are 3*512*512 floats. Returns the NPU time in ms. */
    fun run(input: FloatArray, output: FloatArray): Float {
        inputs[0].writeFloat(input)
        val t0 = System.nanoTime()
        model.run(inputs, outputs)
        val ms = (System.nanoTime() - t0) / 1e6f
        val f = outputs[0].readFloat()
        require(f.size == output.size) { "Unexpected face model output size ${f.size}" }
        System.arraycopy(f, 0, output, 0, output.size)
        return ms
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}

/** Any float32 TFLite model on the NPU, all outputs returned (used for the YuNet face detector). Output order is the model's. */
class FloatNet(ctx: Context, modelFile: File) : AutoCloseable {
    private val env: Environment
    private val model: CompiledModel
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>

    init {
        env = Environment.create(BuiltinNpuAcceleratorProvider(ctx))
        val options = CompiledModel.Options(Accelerator.NPU).apply {
            qualcommOptions = CompiledModel.QualcommOptions(
                htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE
            )
        }
        model = CompiledModel.create(modelFile.absolutePath, options, env)
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
    }

    fun run(input: FloatArray): Array<FloatArray> {
        inputs[0].writeFloat(input)
        model.run(inputs, outputs)
        return Array(outputs.size) { outputs[it].readFloat() }
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
