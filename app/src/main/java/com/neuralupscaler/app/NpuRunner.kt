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

    /** Last-run stage times in ms: flip-in+write, NPU run, read, flip-out. */
    @Volatile var tWrite = 0f; @Volatile var tRun = 0f; @Volatile var tRead = 0f; @Volatile var tFlip = 0f

    /** Tile in, tile out; bytes are uint8-convention (for int8 models: q + 128). */
    fun run(tile: ByteArray): ByteArray {
        val t0 = System.nanoTime()
        val src = if (signed) tile.copyOf().also { flipSign(it) } else tile
        val t1 = System.nanoTime()
        inputs[0].writeInt8(src)
        val t2 = System.nanoTime()
        model.run(inputs, outputs)
        val t3 = System.nanoTime()
        val out = outputs[0].readInt8()
        val t4 = System.nanoTime()
        if (signed) flipSign(out)
        val t5 = System.nanoTime()
        tWrite = (t2 - t0) / 1e6f; tRun = (t3 - t2) / 1e6f; tRead = (t4 - t3) / 1e6f
        tFlip = ((t1 - t0) + (t5 - t4)) / 1e6f
        return out
    }

    override fun close() {
        try { model.close() } catch (_: Throwable) {}
        try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
    }
}
