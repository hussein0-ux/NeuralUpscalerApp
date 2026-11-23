package com.neuralupscaler.app

import android.content.Context
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import java.io.File

/**
 * Runs one tile through a LiteRT CompiledModel on the Hexagon NPU. Throws if NPU setup fails.
 * Quantised models (uint8 / int8) pass bytes straight through. With [floatIo] the model has float32 tensors:
 * bytes are converted to 0..1 floats on the way in and back to bytes on the way out.
 */
class NpuRunner @JvmOverloads constructor(ctx: Context, modelFile: File, private val floatIo: Boolean = false) : ModelRunner {
    private val env: Environment
    private val model: CompiledModel
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>
    private var inFloats = FloatArray(0)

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
    @Volatile override var tWrite = 0f
    @Volatile override var tRun = 0f
    @Volatile override var tRead = 0f
    @Volatile override var tFlip = 0f

    /** Tile in, tile out, raw bytes (int8 models: signed bytes, the GPU handles the sign). */
    override fun run(tile: ByteArray): ByteArray {
        val t0 = System.nanoTime()
        if (floatIo) {
            if (inFloats.size != tile.size) inFloats = FloatArray(tile.size)
            FloatIo.bytesToFloats(tile, inFloats)
            inputs[0].writeFloat(inFloats)
        } else {
            inputs[0].writeInt8(tile)
        }
        val t1 = System.nanoTime()
        model.run(inputs, outputs)
        val t2 = System.nanoTime()
        val out: ByteArray
        if (floatIo) {
            val f = outputs[0].readFloat()
            out = ByteArray(f.size)
            FloatIo.floatsToBytes(f, out)
        } else {
            out = outputs[0].readInt8()
        }
        val t3 = System.nanoTime()
        tWrite = (t1 - t0) / 1e6f; tRun = (t2 - t1) / 1e6f; tRead = (t3 - t2) / 1e6f; tFlip = 0f
        return out
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
