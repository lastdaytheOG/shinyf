package com.amar.vault

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

/**
 * Lightweight, in-memory operational metrics for the indexing subsystem.
 *
 * Why: correctness work is only trustworthy if it's observable. These counters/timers
 * make indexing duration, failures, retries, delete propagation, and reconciliation
 * visible for diagnostics — without a metrics framework and without affecting behaviour.
 *
 * Design: process-local, lock-free (AtomicLong / ConcurrentHashMap). Values reset on
 * process death (acceptable — this is diagnostics, not persisted analytics). No I/O on
 * the hot path; [snapshot] is the only aggregation and is called on demand.
 */
object IndexMetrics {

    // Named event counters (e.g. index.success, index.failure, delete.propagated).
    private val counters = ConcurrentHashMap<String, AtomicLong>()

    // Named timers: total elapsed ms + sample count, for computing averages.
    private data class Timer(val totalMs: AtomicLong = AtomicLong(0), val count: AtomicLong = AtomicLong(0))
    private val timers = ConcurrentHashMap<String, Timer>()

    // ── Counters ────────────────────────────────────────────────────────────
    object Event {
        const val INDEX_SUCCESS = "index.success"
        const val INDEX_FAILURE = "index.failure"
        const val INDEX_SKIPPED_DUP = "index.skipped_duplicate"
        const val INDEX_RETRY = "index.retry"
        const val DOC_PARTIAL_REPAIR = "doc.partial_repair"
        const val DELETE_PROPAGATED = "delete.propagated"
        const val DELETE_FAILED = "delete.failed"
        const val RECONCILE_RUN = "reconcile.run"
        const val RECONCILE_ORPHANS_PRUNED = "reconcile.orphans_pruned"
        // Sprint 4A — PDF text-trust gate outcomes (per page).
        const val PDF_PAGE_TRUSTED = "pdf.page_trusted"
        const val PDF_PAGE_OCR_FALLBACK = "pdf.page_ocr_fallback"
        // Sprint P4 — OCR escalation ladder outcomes (per fallback page). The
        // acceptance rate is THE validation signal for the ladder: accepted pages
        // ran 2 inference passes instead of the full ensemble's 7.
        const val PDF_OCR_TIER1_ACCEPTED = "pdf.ocr_tier1_accepted"
        const val PDF_OCR_ESCALATED = "pdf.ocr_escalated"
        // Sprint E4 — pathological-OCR guard hit counters (the "optimization hit rate"
        // signal: each counts one pipeline unit where a guard actually fired).
        const val OCR_TESS_TIMEOUT = "ocr.tess_timeout"
        const val OCR_TESS_INPUT_DOWNSCALED = "ocr.tess_input_downscaled"
        const val OCR_UPSCALE_BYPASSED = "ocr.upscale_bypassed"
        // Sprint S2 — embedding truncation visibility: one count per embed() call whose
        // pre-truncation token count exceeded the model's content window (MAX_SEQ_LEN − 2).
        // Truncation percentage = embed.truncated / embed.tokens_pre_truncation.count.
        const val EMBED_TRUNCATED = "embed.truncated"
        // Sprint S2 — bulk pre-decode dedup: candidate skipped BEFORE bitmap decode because
        // its URI is already indexed and MediaStore says it is unmodified since then.
        const val INDEX_SKIPPED_PRE_DECODE = "index.skipped_pre_decode"
        // Sprint S2 — adaptive bulk cooldown: a post-burst cooldown that the fixed policy
        // would have slept but the thermal signal said was unnecessary (device cool).
        const val BULK_COOLDOWN_SKIPPED = "bulk.cooldown_skipped"
    }

    object Timing {
        const val INDEX_TOTAL = "index.total_ms"
        const val OCR = "ocr_ms"
        const val EMBED = "embed_ms"
        const val META_EXTRACT = "meta_extract_ms"
        // Sprint 4A — PDF trust gate: OCR-fallback wall clock per page, and the trust
        // score recorded as milli-units (score × 1000) so the timer's avg is usable.
        const val PDF_OCR_FALLBACK = "pdf.ocr_fallback_ms"
        const val PDF_TRUST_SCORE_MILLI = "pdf.trust_score_milli"
        // Sprint P1 — document-path stage timings (PDF/Word/Excel/EPUB), recorded by
        // DocumentIndexer.doIndex and surfaced by the Sprint 3C IndexingBenchmark.
        const val DOC_EXTRACT = "doc.extract_ms"
        const val DOC_DEDUP = "doc.dedup_ms"
        const val DOC_INDEX_TOTAL = "doc.index_total_ms"
        // Sprint P1.1 — PDF extraction sub-stages (all nested inside DOC_EXTRACT;
        // never sum them WITH it). One sample per document: the per-page stages are
        // sub-millisecond on trusted pages, so PdfFormatExtractor accumulates nanos
        // across the document and records a single rounded-ms sample per stage.
        // PDF_STRIP covers page traversal + PDFTextStripper together — PDFBox walks
        // the page tree inside getText(), so they are inseparable without changing
        // extraction behavior. Wall-clock trust time is PDF_TRUST (distinct from
        // PDF_TRUST_SCORE_MILLI, which records the score VALUE, not a duration).
        const val PDF_OPEN = "pdf.open_ms"
        const val PDF_LOAD = "pdf.load_ms"
        const val PDF_STRIP = "pdf.strip_ms"
        const val PDF_NFC = "pdf.nfc_ms"
        const val PDF_TRUST = "pdf.trust_ms"
        const val PDF_CHUNK = "pdf.chunk_ms"
        // Sprint P3 — OCR ensemble stage timings. Samples come from BOTH consumers of
        // the ensemble (screenshot/image indexing AND the PDF trust-gate fallback) —
        // one sample per engine invocation, not per page. There is no separate
        // Tesseract-Hindi metric because Tesseract runs ONCE per input as "eng+hin".
        // Since Sprint P3, PDF_OCR_FALLBACK covers the ensemble only; the page render
        // is measured separately as OCR_RENDER (the two overlap in wall time under
        // the pipelined fallback, so they must not be summed against wall clock).
        const val OCR_RENDER = "ocr.render_ms"
        // Sprint P4 — escalation-only 300dpi render (replaces the 2× raster upscale).
        const val OCR_RENDER_HIRES = "ocr.render_hires_ms"
        const val OCR_PREPROCESS = "ocr.preprocess_ms"
        const val OCR_MLKIT_EN = "ocr.mlkit_en_ms"
        const val OCR_MLKIT_HI = "ocr.mlkit_hi_ms"
        const val OCR_TESSERACT = "ocr.tesseract_ms"
        const val OCR_MERGE = "ocr.merge_ms"
        const val OCR_NFC = "ocr.nfc_ms"
        // Sprint E4 — time spent WAITING for the process-wide Tesseract mutex (previously
        // invisible: OCR_TESSERACT is timed inside the lock). This is the serialization-
        // amplification signal: one pathological page stalls every other document's
        // strategy 5 in the process, which is how a slow page becomes a slow BATCH.
        const val OCR_TESSERACT_QUEUE = "ocr.tesseract_queue_ms"
        // ── Sprint S2 — embedding cost decomposition (Solution-2 Phase 1) ─────────
        // EMBED (above) stays the per-item umbrella: the whole embed→HNSW loop wall time,
        // unchanged so pre-S2 reports remain comparable. The keys below break it down.
        // One-time ONNX session + tokenizer construction (never steady-state inference).
        const val EMBED_INIT = "embed.init_ms"
        // Wait for the process-wide embed mutex (serialization amplification — search
        // queries and indexing share the same single-lane engine).
        const val EMBED_QUEUE = "embed.queue_ms"
        // Warm single-inference compute (tensor prep + session.run + pooling), inside the lock.
        const val EMBED_COMPUTE = "embed.compute_ms"
        // The instance's FIRST inference — EP warm-up etc. Recorded here INSTEAD of
        // EMBED_COMPUTE so cold-start never pollutes steady-state numbers.
        const val EMBED_COLD = "embed.cold_first_inference_ms"
        // Content-token count BEFORE truncation, one sample per embed() call — .avg is the
        // real token load; compare with the MAX_SEQ_LEN−2 window to size the truncation loss.
        const val EMBED_TOKENS = "embed.tokens_pre_truncation"
        // Warm compute latency bucketed by tokens actually SUPPLIED to the model
        // (min(preTruncation, MAX_SEQ_LEN−2)) — the "latency by token-count bucket" report.
        const val EMBED_COMPUTE_TOK_LE32 = "embed.compute_ms.tok_le32"
        const val EMBED_COMPUTE_TOK_LE64 = "embed.compute_ms.tok_33_64"
        const val EMBED_COMPUTE_TOK_LE96 = "embed.compute_ms.tok_65_96"
        const val EMBED_COMPUTE_TOK_GT96 = "embed.compute_ms.tok_97_126"
        // Native HNSW insert (indexVector), per chunk — previously folded invisibly into EMBED.
        const val HNSW_INSERT = "hnsw.insert_ms"
        // ── Sprint S2 — image decode visibility (Solution-2 Claim C) ──────────────
        // Full-bitmap decode wall time (bulk decodeStream + BitmapDecoding.loadSoftware).
        const val DECODE = "decode.image_ms"
        // Decoded geometry, megapixels ×100 (one sample per decode) — .avg/100 = mean MP.
        const val DECODE_MEGAPIXELS_X100 = "decode.image_megapixels_x100"
        // Actual post-burst cooldown slept by the bulk path (adaptive policy) — the
        // before/after signal for the removed fixed 2s sleeps.
        const val BULK_COOLDOWN = "bulk.cooldown_ms"
    }

    fun increment(name: String, delta: Long = 1) {
        counters.computeIfAbsent(name) { AtomicLong(0) }.addAndGet(delta)
    }

    fun recordDuration(name: String, ms: Long) {
        val t = timers.computeIfAbsent(name) { Timer() }
        t.totalMs.addAndGet(ms)
        t.count.incrementAndGet()
    }

    /** Convenience: time a block, record under [name], and return its result. */
    inline fun <T> timed(name: String, block: () -> T): T {
        val start = System.currentTimeMillis()
        try {
            return block()
        } finally {
            recordDuration(name, System.currentTimeMillis() - start)
        }
    }

    /** Immutable point-in-time view for diagnostics/logging. */
    fun snapshot(): Map<String, Long> {
        val out = LinkedHashMap<String, Long>()
        counters.forEach { (k, v) -> out[k] = v.get() }
        timers.forEach { (k, t) ->
            val c = t.count.get()
            out["$k.count"] = c
            out["$k.total"] = t.totalMs.get()
            out["$k.avg"] = if (c > 0) t.totalMs.get() / c else 0
        }
        return out
    }

    fun logSnapshot(tag: String = "IndexMetrics") {
        VaultLog.i(tag, "metrics: " + snapshot().entries.joinToString(", ") { "${it.key}=${it.value}" })
    }
}
