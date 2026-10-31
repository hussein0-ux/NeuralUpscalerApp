package com.neuralupscaler.app

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/** Runs one uint8 tile through a LiteRT CompiledModel on the Hexagon NPU. Throws if NPU setup fails. */
class NpuRunner(ctx: Context, modelFile: File) : AutoCloseable {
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

    /** uint8 NHWC tile in, uint8 NHWC tile out. */
    fun run(tile: ByteArray): ByteArray {
        inputs[0].writeInt8(tile)
        model.run(inputs, outputs)
        return outputs[0].readInt8()
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
