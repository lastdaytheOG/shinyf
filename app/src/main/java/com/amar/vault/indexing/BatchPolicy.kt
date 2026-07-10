package com.amar.vault.indexing

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager

/**
 * Pacing strategy — **pacing only**. Determines how many candidates to process before pausing and
 * how long to pause. It owns no scheduling, no checkpointing, no decode, no pipeline access.
 *
 * Each trigger supplies its own implementation; [DiscoveryEngine] executes it blindly with zero
 * trigger branching. Genuine polymorphism (two real, non-interchangeable pacing behaviours), so an
 * interface is justified per the standing rule.
 */
interface BatchPolicy {
    /** Size of the next batch given how many candidates remain. The engine caps this at [remaining]. */
    fun nextBatchSize(remaining: Int): Int

    /** Delay to apply after a batch completes. [isFinalBatch] lets a policy skip the trailing pause. */
    fun postBatchDelayMs(isFinalBatch: Boolean): Long
}

/**
 * Fixed-size bursts with an unconditional cool-down between them — the bulk path's pacing.
 *
 * Verbatim behaviour of `BulkScanWorker`'s `(i+1) % BATCH_SIZE == 0 && i < size-1 → delay`: a
 * constant [size] burst, a constant [delayMs] pause after every burst **except the final one**.
 */
class FixedBurstBatchPolicy(
    private val size: Int,
    private val delayMs: Long,
) : BatchPolicy {
    override fun nextBatchSize(remaining: Int): Int = size
    override fun postBatchDelayMs(isFinalBatch: Boolean): Long = if (isFinalBatch) 0L else delayMs
}

/**
 * Sprint S2 — Solution-2 Phase 6 (minimal): the bulk path's pacing, replacing
 * [FixedBurstBatchPolicy]'s UNCONDITIONAL cool-down with a thermal-conditional one.
 *
 * The fixed 2s sleep after every 8-item burst exists purely as thermal protection, but it
 * was paid even on a cool device — on the measured 57-item corpus that is 7 × 2s = 14s of
 * guaranteed sleep (~12% of the 118.4s wall). This policy keeps the burst size (so the
 * thermal signal is re-read every 8 items — finer-grained than the 200-item adaptive
 * policy) and makes the delay honest:
 *
 *   - thermal signal unavailable (API < 29 / no PowerManager) → the LEGACY fixed delay,
 *     byte-identical pacing to pre-S2 — never less protection than before;
 *   - device cool (status < MODERATE) → no sleep (counted: BULK_COOLDOWN_SKIPPED);
 *   - thermal ≥ MODERATE → the SAME exponential backoff as [ThermalAdaptiveBatchPolicy]
 *     (2000·2^min(status,4)) — strictly MORE protective than the fixed 2s when hot.
 *
 * Actually-slept cooldowns are recorded (BULK_COOLDOWN) so before/after is measurable.
 * The thermal read is injected so the decision table is host-testable.
 */
class AdaptiveCooldownBurstPolicy(
    private val size: Int,
    private val legacyDelayMs: Long,
    /** Returns the current thermal status (0=NONE … 6=SHUTDOWN), or null when unavailable. */
    private val thermalStatus: () -> Int?,
) : BatchPolicy {

    constructor(context: Context, size: Int, legacyDelayMs: Long) : this(
        size,
        legacyDelayMs,
        thermalStatus = thermalReader(context.getSystemService(PowerManager::class.java)),
    )

    override fun nextBatchSize(remaining: Int): Int = size

    override fun postBatchDelayMs(isFinalBatch: Boolean): Long {
        if (isFinalBatch) return 0L
        val thermal = thermalStatus()
        val delay = when {
            thermal == null -> legacyDelayMs                     // no signal → legacy fixed pacing
            thermal < THERMAL_STATUS_MODERATE -> 0L              // cool → no sleep
            else -> 2000L * (1 shl thermal.coerceAtMost(4))      // hot → exponential backoff
        }
        if (delay == 0L) {
            com.amar.vault.IndexMetrics.increment(com.amar.vault.IndexMetrics.Event.BULK_COOLDOWN_SKIPPED)
        } else {
            com.amar.vault.IndexMetrics.recordDuration(com.amar.vault.IndexMetrics.Timing.BULK_COOLDOWN, delay)
        }
        return delay
    }

    private companion object {
        const val THERMAL_STATUS_MODERATE = 3

        fun thermalReader(pm: PowerManager?): () -> Int? = {
            if (Build.VERSION.SDK_INT >= 29 && pm != null) pm.currentThermalStatus else null
        }
    }
}

/**
 * Thermal- and memory-adaptive pacing — the foreground and nightly paths' shared strategy.
 *
 * Verbatim behaviour of `ThermalAwareBatchProcessor` / `IndexingForegroundService`: batch size
 * scales down under thermal pressure or low memory (10/50/30/200), and an exponential backoff
 * (`2000 · 2^min(thermal,4)`) is applied after every batch — including the final one — whenever
 * thermal ≥ MODERATE(3). Thermal/memory are read fresh each call, exactly as before.
 */
class ThermalAdaptiveBatchPolicy(context: Context) : BatchPolicy {

    private val thermalManager = context.getSystemService(PowerManager::class.java)
    private val activityManager = context.getSystemService(ActivityManager::class.java)

    override fun nextBatchSize(remaining: Int): Int = when {
        thermalStatus() >= THERMAL_STATUS_SEVERE   -> 10   // hot — go slow
        thermalStatus() >= THERMAL_STATUS_MODERATE -> 50   // warm
        freeMemoryMb() < 200                       -> 30   // low RAM
        else                                       -> 200  // cool + charging = full speed
    }

    override fun postBatchDelayMs(isFinalBatch: Boolean): Long {
        val thermal = thermalStatus()
        // Exponential backoff if thermal pressure rises (applies after every batch, as before).
        return if (thermal >= THERMAL_STATUS_MODERATE) 2000L * (1 shl thermal.coerceAtMost(4)) else 0L
    }

    private fun thermalStatus(): Int =
        if (Build.VERSION.SDK_INT >= 29) thermalManager?.currentThermalStatus ?: 0 else 0

    private fun freeMemoryMb(): Long {
        val info = ActivityManager.MemoryInfo()
        activityManager?.getMemoryInfo(info)
        return info.availMem / (1024 * 1024)
    }

    companion object {
        private const val THERMAL_STATUS_MODERATE = 3
        private const val THERMAL_STATUS_SEVERE   = 5
    }
}
