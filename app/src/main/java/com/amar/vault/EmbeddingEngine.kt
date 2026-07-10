package com.amar.vault

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OrtSession.SessionOptions.OptLevel
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.LongBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

class EmbeddingEngine(context: Context) {

    companion object {
        // Single source of truth in VaultConfig — the vector store references the same
        // constant, so the embedder and HNSW index can never disagree on dimension.
        const val EMBEDDING_DIM = VaultConfig.Embedding.DIM
        const val MAX_SEQ_LEN   = VaultConfig.Embedding.MAX_SEQ_LEN
        private const val MODEL_FILE  = "bge-m3-ocr-int4.onnx"
        private const val MODEL_CACHE = "bge_m3_cached.onnx"

        fun warmUp(context: Context) {
            copyModelToStorage(context)
        }

        /**
         * Sprint S2 — warm compute latency bucketed by the tokens actually SUPPLIED to the
         * model (post-truncation content tokens). Pure mapping, host-testable.
         */
        fun tokenBucketMetric(suppliedTokens: Int): String = when {
            suppliedTokens <= 32 -> IndexMetrics.Timing.EMBED_COMPUTE_TOK_LE32
            suppliedTokens <= 64 -> IndexMetrics.Timing.EMBED_COMPUTE_TOK_LE64
            suppliedTokens <= 96 -> IndexMetrics.Timing.EMBED_COMPUTE_TOK_LE96
            else                 -> IndexMetrics.Timing.EMBED_COMPUTE_TOK_GT96
        }

        private fun copyModelToStorage(context: Context): File {
            val cacheFile = File(context.filesDir, MODEL_CACHE)
            if (!cacheFile.exists()) {
                context.assets.open(MODEL_FILE).use { input ->
                    cacheFile.outputStream().use { output ->
                        input.copyTo(output, bufferSize = 8 * 1024 * 1024)
                    }
                }
            }
            return cacheFile
        }
    }

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val tokenizer: SimpleTokenizer

    // ELITE FIX: Protects native zero-copy memory from concurrent Search vs Indexing writes
    private val embedMutex = Mutex()

    // Sprint S2 — cold-start isolation: the instance's first inference (EP warm-up, lazy
    // kernel compilation) is recorded as EMBED_COLD, never mixed into EMBED_COMPUTE.
    private val firstInferenceDone = AtomicBoolean(false)

    /**
     * The execution provider this session was CONFIGURED with — honest reporting only.
     * "nnapi" when addNnapi() succeeded; otherwise "cpu-default" (ONNX Runtime's default
     * CPU EP — XNNPACK is NOT explicitly enabled anywhere in this engine; see init).
     * Which nodes NNAPI actually took is not observable through the Java API.
     */
    @Volatile
    var configuredExecutionProvider: String = "cpu-default"
        private set

    // Pre-allocated native C++ memory — reused for every inference call.
    // Zero JVM heap allocations per embed() call.
    private val directInputBuffer: LongBuffer = ByteBuffer
        .allocateDirect(MAX_SEQ_LEN * Long.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asLongBuffer()

    private val directMaskBuffer: LongBuffer = ByteBuffer
        .allocateDirect(MAX_SEQ_LEN * Long.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asLongBuffer()

    private val directTokenTypeBuffer: LongBuffer = ByteBuffer
        .allocateDirect(MAX_SEQ_LEN * Long.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asLongBuffer()

    init {
        // Sprint S2 — initialization is timed separately (EMBED_INIT) and must never be
        // counted as steady-state inference.
        val tInit = System.currentTimeMillis()
        val modelFile = copyModelToStorage(context)

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OptLevel.ALL_OPT)

            val chipset = getChipsetFamily()
            android.util.Log.d("EmbeddingEngine", "Detected chipset: $chipset")

            when (chipset) {
                ChipsetFamily.SNAPDRAGON_8_SERIES,
                ChipsetFamily.SNAPDRAGON_7_SERIES,
                ChipsetFamily.DIMENSITY_9000,
                ChipsetFamily.DIMENSITY_8000 -> {
                    try {
                        addNnapi()
                        configuredExecutionProvider = "nnapi"
                        android.util.Log.d("EmbeddingEngine", "✓ NNAPI EP added (high-end chip)")
                    } catch (e: Exception) {
                        // Honest log (Sprint S2): the fallback is ORT's DEFAULT CPU EP.
                        // XNNPACK is not explicitly enabled anywhere in this engine.
                        android.util.Log.d("EmbeddingEngine", "NNAPI failed → ONNX Runtime default CPU EP: ${e.message}")
                    }
                }
                else -> {
                    // Honest log (Sprint S2): previously claimed "XNNPACK" but no
                    // addXnnpack() call exists — this is ORT's default CPU EP.
                    android.util.Log.d("EmbeddingEngine", "✓ ONNX Runtime default CPU EP (XNNPACK NOT explicitly enabled; mid-range chip)")
                }
            }
        }

        session   = ortEnv.createSession(modelFile.absolutePath, opts)
        tokenizer = SimpleTokenizer(context)
        IndexMetrics.recordDuration(IndexMetrics.Timing.EMBED_INIT, System.currentTimeMillis() - tInit)
    }

    suspend fun embed(text: String, isQuery: Boolean = false): FloatArray {
        // Sprint S2 — tokenization is pure CPU over read-only vocab tables, so it runs
        // OUTSIDE the mutex: concurrent callers no longer serialize on tokenization, and
        // the token stats below never extend the critical section. Output is identical —
        // encode() depends only on `text`.
        val encoded = tokenizer.encode(text, MAX_SEQ_LEN)
        IndexMetrics.recordDuration(IndexMetrics.Timing.EMBED_TOKENS, encoded.totalTokens.toLong())
        if (encoded.truncated) IndexMetrics.increment(IndexMetrics.Event.EMBED_TRUNCATED)
        val suppliedTokens = minOf(encoded.totalTokens, MAX_SEQ_LEN - 2)

        // Sprint S2 — queue wait measured OUTSIDE the lock (same pattern as the Tesseract
        // queue metric): serialization amplification between search and indexing embeds.
        val tQueue = System.currentTimeMillis()

        // Locks the native memory buffers so only one thread can write at a time
        return embedMutex.withLock {
            IndexMetrics.recordDuration(
                IndexMetrics.Timing.EMBED_QUEUE, System.currentTimeMillis() - tQueue
            )
            val tCompute = System.currentTimeMillis()
            val cold = firstInferenceDone.compareAndSet(false, true)
            try {

            // ── Zero-copy: write directly into pre-allocated native memory ────────
            directInputBuffer.clear()
            directMaskBuffer.clear()
            directTokenTypeBuffer.clear()

            for (i in 0 until MAX_SEQ_LEN) {
                directInputBuffer.put(encoded.inputIds[i].toLong())
                directMaskBuffer.put(encoded.attentionMask[i].toLong())
                directTokenTypeBuffer.put(0L)  // token_type_ids always 0
            }

            directInputBuffer.flip()
            directMaskBuffer.flip()
            directTokenTypeBuffer.flip()

            val shape = longArrayOf(1, MAX_SEQ_LEN.toLong())

            // Tensors wrap native memory directly — no data copied
            var inputIdsTensor:    OnnxTensor? = null
            var attentionMaskTensor: OnnxTensor? = null
            var tokenTypeIdsTensor:  OnnxTensor? = null
            var output: OrtSession.Result?       = null

            try {
                inputIdsTensor      = OnnxTensor.createTensor(ortEnv, directInputBuffer,     shape)
                attentionMaskTensor = OnnxTensor.createTensor(ortEnv, directMaskBuffer,      shape)
                tokenTypeIdsTensor  = OnnxTensor.createTensor(ortEnv, directTokenTypeBuffer, shape)

                output = try {
                    session.run(mapOf(
                        "input_ids"      to inputIdsTensor,
                        "attention_mask" to attentionMaskTensor,
                        "token_type_ids" to tokenTypeIdsTensor
                    ))
                } catch (e: Exception) {
                    session.run(mapOf(
                        "input_ids"      to inputIdsTensor,
                        "attention_mask" to attentionMaskTensor
                    ))
                }

                val rawOutput = output[0].value
                val embedding = FloatArray(EMBEDDING_DIM)

                if (rawOutput is Array<*> && rawOutput[0] is FloatArray) {
                    val pooled = rawOutput[0] as FloatArray
                    System.arraycopy(pooled, 0, embedding, 0, EMBEDDING_DIM)
                } else if (rawOutput is Array<*> && rawOutput[0] is Array<*>) {
                    val hiddenState = rawOutput[0] as Array<FloatArray>
                    var validTokens = 0
                    for (i in 0 until MAX_SEQ_LEN) {
                        if (encoded.attentionMask[i] == 1) {
                            for (j in 0 until EMBEDDING_DIM) {
                                embedding[j] += hiddenState[i][j]
                            }
                            validTokens++
                        }
                    }
                    if (validTokens > 0) {
                        for (j in 0 until EMBEDDING_DIM) {
                            embedding[j] /= validTokens
                        }
                    }
                }

                return@withLock embedding.normalize()

            } finally {
                inputIdsTensor?.close()
                attentionMaskTensor?.close()
                tokenTypeIdsTensor?.close()
                output?.close()
            }

            } finally {
                // Sprint S2 — warm compute vs cold first-inference, recorded disjointly.
                val computeMs = System.currentTimeMillis() - tCompute
                if (cold) {
                    IndexMetrics.recordDuration(IndexMetrics.Timing.EMBED_COLD, computeMs)
                } else {
                    IndexMetrics.recordDuration(IndexMetrics.Timing.EMBED_COMPUTE, computeMs)
                    IndexMetrics.recordDuration(tokenBucketMetric(suppliedTokens), computeMs)
                }
            }
        }
    }

    private enum class ChipsetFamily {
        SNAPDRAGON_8_SERIES, SNAPDRAGON_7_SERIES,
        SNAPDRAGON_6_SERIES, SNAPDRAGON_4_SERIES,
        DIMENSITY_9000, DIMENSITY_8000,
        DIMENSITY_7000, DIMENSITY_6000, UNKNOWN
    }

    private fun getChipsetFamily(): ChipsetFamily {
        val hardware = android.os.Build.HARDWARE.lowercase()
        val board    = android.os.Build.BOARD.lowercase()
        val soc      = try {
            android.os.Build::class.java.getField("SOC_MODEL")
                .get(null).toString().lowercase()
        } catch (e: Exception) { "" }

        val combined = "$hardware $board $soc"
        android.util.Log.d("EmbeddingEngine", "Hardware: $combined")

        return when {
            combined.contains("sm8")  || combined.contains("8gen") || combined.contains("8 gen")  -> ChipsetFamily.SNAPDRAGON_8_SERIES
            combined.contains("sm7")  || combined.contains("7gen") || combined.contains("7 gen") || combined.contains("sm7s") -> ChipsetFamily.SNAPDRAGON_7_SERIES
            combined.contains("sm6")  || combined.contains("6gen") || combined.contains("695")   || combined.contains("690") || combined.contains("680") -> ChipsetFamily.SNAPDRAGON_6_SERIES
            combined.contains("sm4")  || combined.contains("4gen") || combined.contains("480")   || combined.contains("460") -> ChipsetFamily.SNAPDRAGON_4_SERIES
            combined.contains("mt6989") || combined.contains("mt6985") || combined.contains("mt6983") || combined.contains("dimensity 9") -> ChipsetFamily.DIMENSITY_9000
            combined.contains("mt6895") || combined.contains("mt6891") || combined.contains("dimensity 8") -> ChipsetFamily.DIMENSITY_8000
            combined.contains("mt6886") || combined.contains("mt6855") || combined.contains("dimensity 7") -> ChipsetFamily.DIMENSITY_7000
            combined.contains("mt6835") || combined.contains("mt6833") || combined.contains("dimensity 6") -> ChipsetFamily.DIMENSITY_6000
            else -> ChipsetFamily.UNKNOWN
        }
    }

    private fun FloatArray.normalize(): FloatArray {
        val norm = sqrt(this.sumOf { (it * it).toDouble() }).toFloat()
        return if (norm > 0f) FloatArray(size) { this[it] / norm } else this
    }

    fun close() {
        session.close()
        ortEnv.close()
    }
}