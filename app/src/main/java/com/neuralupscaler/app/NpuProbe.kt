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


    private fun nativeLibs(ctx: Context): String {
        val dir = File(ctx.applicationInfo.nativeLibraryDir)
        val names = dir.list()?.filter { n ->
            n.contains("Qnn", true) || n.contains("LiteRt", true) || n.contains("litert", true) || n.contains("dispatch", true)
        }?.sorted() ?: emptyList()
        return "Native libs in ${dir.path}: " + if (names.isEmpty()) "NONE FOUND" else names.joinToString(", ")
    }

    /** Own-process log lines about LiteRT/QNN/NPU, so no adb is needed. */
    private fun logTail(): String = try {
        val pid = android.os.Process.myPid()
        val p = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-t", "1500", "--pid=$pid"))
        val re = Regex("litert|qnn|htp|dispatch|compiler|npu|delegate|hexagon|fastrpc|adsp", RegexOption.IGNORE_CASE)
        val lines = p.inputStream.bufferedReader().readLines().filter { re.containsMatchIn(it) }
        if (lines.isEmpty()) "(no matching log lines)"
        else lines.takeLast(40).joinToString("\n") { if (it.length > 170) it.substring(0, 170) else it }
    } catch (t: Throwable) {
        "(log read failed: ${t.javaClass.simpleName}: ${t.message})"
    }

    @JvmStatic
    fun run(ctx: Context, modelFile: File, inputBytes: Int): String {
        val sb = StringBuilder("LiteRT CompiledModel probe (${modelFile.name})\n")

        sb.append(nativeLibs(ctx)).append("\n")
        var env: Environment? = null
        try {
            val provider = BuiltinNpuAcceleratorProvider(ctx)
            sb.append("NPU provider: deviceSupported=${provider.isDeviceSupported()}, libraryReady=${provider.isLibraryReady()}\n")
            try { sb.append("NPU library dir: ${provider.getLibraryDir()}\n") } catch (t: Throwable) { }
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
        sb.append("\n\n--- LiteRT/QNN log lines ---\n").append(logTail())
        Log.i(TAG, sb.toString())
        return sb.toString()
    }
}
