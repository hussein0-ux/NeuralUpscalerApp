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

    /** True for int8 models: callers use unsigned (q + 128) bytes, flipped to/from two's complement here. */
    @Volatile private var signed = false
    fun setSigned(v: Boolean) { signed = v }

    private fun flipSign(a: ByteArray) {
        val lb = java.nio.ByteBuffer.wrap(a).asLongBuffer()
        for (i in 0 until lb.limit()) lb.put(i, lb.get(i) xor -0x7f7f7f7f7f7f7f80L) // 0x8080808080808080
        for (i in (a.size and 7.inv()) until a.size) a[i] = (a[i].toInt() xor 0x80).toByte()
    }

    /** Tile in, tile out; bytes are uint8-convention (for int8 models: q + 128). */
    fun run(tile: ByteArray): ByteArray {
        val src = if (signed) tile.copyOf().also { flipSign(it) } else tile
        inputs[0].writeInt8(src)
        model.run(inputs, outputs)
        val out = outputs[0].readInt8()
        if (signed) flipSign(out)
        return out
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
