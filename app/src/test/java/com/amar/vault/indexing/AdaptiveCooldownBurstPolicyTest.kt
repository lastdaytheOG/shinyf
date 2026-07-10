package com.amar.vault.indexing

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Sprint S2 — pure-JVM tests for the bulk path's thermal-conditional cool-down. The
 * central safety property: the policy is never LESS protective than the fixed 2s it
 * replaces — no thermal signal ⇒ legacy pacing; hot ⇒ the (longer) exponential backoff.
 */
class AdaptiveCooldownBurstPolicyTest {

    private fun policy(thermal: Int?) = AdaptiveCooldownBurstPolicy(
        size = 8, legacyDelayMs = 2000L, thermalStatus = { thermal },
    )

    @Test
    fun `burst size is fixed regardless of remaining`() {
        assertEquals(8, policy(0).nextBatchSize(1000))
        assertEquals(8, policy(null).nextBatchSize(3))
    }

    @Test
    fun `no thermal signal - legacy fixed delay (never less protection than pre-S2)`() {
        assertEquals(2000L, policy(null).postBatchDelayMs(isFinalBatch = false))
    }

    @Test
    fun `cool device - cooldown skipped`() {
        assertEquals(0L, policy(0).postBatchDelayMs(isFinalBatch = false)) // NONE
        assertEquals(0L, policy(1).postBatchDelayMs(isFinalBatch = false)) // LIGHT
        assertEquals(0L, policy(2).postBatchDelayMs(isFinalBatch = false)) // MODERATE-1
    }

    @Test
    fun `hot device - exponential backoff, strictly more protective than the fixed 2s`() {
        assertEquals(16_000L, policy(3).postBatchDelayMs(isFinalBatch = false)) // MODERATE
        assertEquals(32_000L, policy(4).postBatchDelayMs(isFinalBatch = false)) // SEVERE
        assertEquals(32_000L, policy(5).postBatchDelayMs(isFinalBatch = false)) // capped at 2^4
        assertEquals(32_000L, policy(6).postBatchDelayMs(isFinalBatch = false)) // SHUTDOWN, capped
    }

    @Test
    fun `final batch never sleeps (same as the fixed policy)`() {
        assertEquals(0L, policy(null).postBatchDelayMs(isFinalBatch = true))
        assertEquals(0L, policy(5).postBatchDelayMs(isFinalBatch = true))
    }
}
