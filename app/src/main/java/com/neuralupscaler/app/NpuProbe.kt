package com.neuralupscaler.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.File

/**
 * One-shot diagnostic: tries the same .tflite on LiteRT CompiledModel with NPU, GPU, then CPU and
 * reports init time, median/p95 run time and the exact error for anything that fails.
 * Uses only documented CompiledModel calls. Blocking: call off the UI/GL thread.
 */
object NpuProbe {
    private const val TAG = "NpuProbe"
    private const val RUNS = 8

    @JvmStatic
    fun run(ctx: Context, modelFile: File, inputElements: Int): String {
        val sb = StringBuilder("LiteRT CompiledModel probe (${modelFile.name})\n")
        val targets = listOf(
            "NPU" to Accelerator.NPU,
            "GPU" to Accelerator.GPU,
            "CPU" to Accelerator.CPU,
        )
        for ((name, acc) in targets) {
            sb.append("\n$name: ")
            try {
                val t0 = SystemClock.elapsedRealtimeNanos()
                CompiledModel.create(modelFile.absolutePath, CompiledModel.Options(acc)).use { model ->
                    val initMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    val inputs = model.createInputBuffers()
                    val outputs = model.createOutputBuffers()
                    var writeNote = ""
                    try {
                        inputs[0].writeFloat(FloatArray(inputElements) { 0.5f })
                    } catch (t: Throwable) {
                        writeNote = " (writeFloat failed: ${t.javaClass.simpleName}: ${t.message})"
                    }
                    model.run(inputs, outputs) // warm-up
                    val ms = DoubleArray(RUNS)
                    for (i in 0 until RUNS) {
                        val s = SystemClock.elapsedRealtimeNanos()
                        model.run(inputs, outputs)
                        ms[i] = (SystemClock.elapsedRealtimeNanos() - s) / 1e6
                    }
                    ms.sort()
                    sb.append(String.format("init %.0f ms, run median %.1f ms, p95 %.1f ms%s", initMs, ms[RUNS / 2], ms[RUNS - 1], writeNote))
                }
            } catch (t: Throwable) {
                Log.w(TAG, "$name failed", t)
                sb.append("FAILED ${t.javaClass.simpleName}: ${t.message}")
            }
        }
        sb.append("\n\nNote: an accelerator request can fall back internally; judge NPU by its speed vs CPU.")
        Log.i(TAG, sb.toString())
        return sb.toString()
    }
}
