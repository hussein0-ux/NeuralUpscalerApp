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

    /** Last-run stage times in ms. */
    @Volatile var tWrite = 0f; @Volatile var tRun = 0f; @Volatile var tRead = 0f; @Volatile var tFlip = 0f

    /** Tile in, tile out, raw bytes (int8 models: signed bytes, the GPU handles the sign). */
    fun run(tile: ByteArray): ByteArray {
        val t0 = System.nanoTime()
        inputs[0].writeInt8(tile)
        val t1 = System.nanoTime()
        model.run(inputs, outputs)
        val t2 = System.nanoTime()
        val out = outputs[0].readInt8()
        val t3 = System.nanoTime()
        tWrite = (t1 - t0) / 1e6f; tRun = (t2 - t1) / 1e6f; tRead = (t3 - t2) / 1e6f; tFlip = 0f
        return out
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
