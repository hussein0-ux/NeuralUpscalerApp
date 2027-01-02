package com.neuralupscaler.app

import android.content.Context
import android.net.Uri
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File

/**
 * Times any .tflite on the Hexagon NPU with whatever is in the input buffers (speed only, output is ignored).
 * Used to check whether a model such as a face restorer fits the frame budget before any pipeline work.
 */
object NpuBench {
    private const val WARMUP = 3
    private const val RUNS = 20

    /** Returns a short report. Throws if the NPU cannot compile the model. */
    @JvmStatic
    fun run(ctx: Context, uri: Uri): String {
        val f = File(ctx.cacheDir, "bench_model.tflite")
        ctx.contentResolver.openInputStream(uri)!!.use { src -> f.outputStream().use { src.copyTo(it) } }
        val mb = f.length() / 1048576
        var env: Environment? = null
        var model: CompiledModel? = null
        try {
            val t0 = System.nanoTime()
            env = Environment.create(BuiltinNpuAcceleratorProvider(ctx))
            val options = CompiledModel.Options(Accelerator.NPU).apply {
                qualcommOptions = CompiledModel.QualcommOptions(
                    htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE
                )
            }
            model = CompiledModel.create(f.absolutePath, options, env)
            val inputs = model.createInputBuffers()
            val outputs = model.createOutputBuffers()
            val loadMs = (System.nanoTime() - t0) / 1e6f
            repeat(WARMUP) { model.run(inputs, outputs) }
            val times = FloatArray(RUNS)
            for (i in 0 until RUNS) {
                val a = System.nanoTime()
                model.run(inputs, outputs)
                times[i] = (System.nanoTime() - a) / 1e6f
            }
            times.sort()
            return "NPU run (HTP, high performance), $mb MB model\n" +
                "median ${"%.1f".format(times[RUNS / 2])} ms | best ${"%.1f".format(times[0])} ms | " +
                "worst ${"%.1f".format(times[RUNS - 1])} ms over $RUNS runs\n" +
                "load + compile ${"%.0f".format(loadMs)} ms (one time)"
        } finally {
            try { model?.close() } catch (_: Throwable) {}
            try { (env as? AutoCloseable)?.close() } catch (_: Throwable) {}
            f.delete()
        }
    }
}
