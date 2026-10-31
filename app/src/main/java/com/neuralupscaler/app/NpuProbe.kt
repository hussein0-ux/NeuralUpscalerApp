package com.neuralupscaler.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File

/**
 * One-shot diagnostic: runs the same uint8 .tflite on LiteRT CompiledModel with NPU, GPU, then CPU.
 * NPU runs use an Environment built from BuiltinNpuAcceleratorProvider (without it the NPU request
 * silently falls back to CPU). Reports provider/library status, init time, run and read-back time.
 * Blocking: call off the UI/GL thread.
 */
object NpuProbe {
    private const val TAG = "NpuProbe"
    private const val RUNS = 8

    @JvmStatic
    fun run(ctx: Context, modelFile: File, inputBytes: Int): String {
        val sb = StringBuilder("LiteRT CompiledModel probe (${modelFile.name})\n")

        var env: Environment? = null
        try {
            val provider = BuiltinNpuAcceleratorProvider(ctx)
            sb.append("NPU provider: deviceSupported=${provider.isDeviceSupported()}, libraryReady=${provider.isLibraryReady()}\n")
            env = Environment.create(provider)
            sb.append("Environment accelerators: ${env.getAvailableAccelerators()}\n")
        } catch (t: Throwable) {
            Log.w(TAG, "env failed", t)
            sb.append("Environment FAILED ${t.javaClass.simpleName}: ${t.message}\n")
        }

        val targets = listOf("NPU" to Accelerator.NPU, "GPU" to Accelerator.GPU, "CPU" to Accelerator.CPU)
        for ((name, acc) in targets) {
            sb.append("\n$name: ")
            try {
                val options = CompiledModel.Options(acc).apply {
                    if (acc == Accelerator.NPU) {
                        qualcommOptions = CompiledModel.QualcommOptions(
                            htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.HIGH_PERFORMANCE
                        )
                    }
                }
                val t0 = SystemClock.elapsedRealtimeNanos()
                val model = if (env != null) CompiledModel.create(modelFile.absolutePath, options, env)
                            else CompiledModel.create(modelFile.absolutePath, options)
                model.use {
                    val initMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                    val inputs = it.createInputBuffers()
                    val outputs = it.createOutputBuffers()
                    var note = ""
                    try {
                        inputs[0].writeInt8(ByteArray(inputBytes) { 127 })
                    } catch (t: Throwable) {
                        note = " (writeInt8 failed: ${t.javaClass.simpleName}: ${t.message})"
                    }
                    it.run(inputs, outputs) // warm-up
                    val run = DoubleArray(RUNS)
                    val read = DoubleArray(RUNS)
                    for (i in 0 until RUNS) {
                        val s = SystemClock.elapsedRealtimeNanos()
                        it.run(inputs, outputs)
                        val m = SystemClock.elapsedRealtimeNanos()
                        outputs[0].readInt8()
                        val e = SystemClock.elapsedRealtimeNanos()
                        run[i] = (m - s) / 1e6
                        read[i] = (e - m) / 1e6
                    }
                    run.sort(); read.sort()
                    sb.append(String.format("init %.0f ms, run median %.1f ms (p95 %.1f), readback median %.1f ms%s",
                        initMs, run[RUNS / 2], run[RUNS - 1], read[RUNS / 2], note))
                }
            } catch (t: Throwable) {
                Log.w(TAG, "$name failed", t)
                sb.append("FAILED ${t.javaClass.simpleName}: ${t.message}")
            }
        }
        sb.append("\n\nIf NPU timing is about equal to CPU, it fell back to CPU: check provider libraryReady above.")
        Log.i(TAG, sb.toString())
        return sb.toString()
    }
}
