package com.amar.vault.indexing

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Sprint S2 — pure-JVM tests for the bulk pre-decode dedup gate. The central safety
 * property: the gate may only ever skip content the pHash check would have skipped
 * anyway — changed, unknown, or racy candidates MUST fall through to decode.
 */
class PreDecodeDedupTest {

    private val margin = PreDecodeDedup.SAFETY_MARGIN_MS

    // ── Never skip without positive evidence ─────────────────────────────────

    @Test
    fun `never indexed - not skipped`() {
        assertFalse(PreDecodeDedup.shouldSkip(dateModifiedSec = 1_000_000, indexedAtMs = null))
    }

    @Test
    fun `unknown modification time - not skipped`() {
        assertFalse(PreDecodeDedup.shouldSkip(dateModifiedSec = 0, indexedAtMs = 5_000_000_000L))
        assertFalse(PreDecodeDedup.shouldSkip(dateModifiedSec = -1, indexedAtMs = 5_000_000_000L))
    }

    @Test
    fun `modified after indexing - not skipped`() {
        val indexedAt = 5_000_000_000L
        val modifiedAfterSec = (indexedAt + 60_000) / 1000
        assertFalse(PreDecodeDedup.shouldSkip(modifiedAfterSec, indexedAt))
    }

    @Test
    fun `modified during the indexing run (inside safety margin) - not skipped`() {
        // The in-flight-modification race: DATE_MODIFIED ≤ row timestamp but only barely —
        // the indexed text could be from the pre-modification pixels. Must decode.
        val indexedAt = 5_000_000_000L
        val modifiedJustBeforeSec = (indexedAt - margin / 2) / 1000
        assertFalse(PreDecodeDedup.shouldSkip(modifiedJustBeforeSec, indexedAt))
    }

    // ── The intended skip: genuinely unchanged, comfortably older than the row ──

    @Test
    fun `unmodified since well before indexing - skipped`() {
        val indexedAt = 5_000_000_000L
        val modifiedLongBeforeSec = (indexedAt - margin - 1_000) / 1000
        assertTrue(PreDecodeDedup.shouldSkip(modifiedLongBeforeSec, indexedAt))
    }

    @Test
    fun `typical no-op rescan (photo indexed days after capture) - skipped`() {
        val capturedSec = 1_700_000_000L                       // photo taken
        val indexedAt = (capturedSec + 3 * 24 * 3600) * 1000L  // indexed 3 days later
        assertTrue(PreDecodeDedup.shouldSkip(capturedSec, indexedAt))
    }

    @Test
    fun `margin boundary is exact`() {
        val modifiedSec = 4_000_000L
        val boundary = modifiedSec * 1000 + margin
        assertTrue(PreDecodeDedup.shouldSkip(modifiedSec, boundary))
        assertFalse(PreDecodeDedup.shouldSkip(modifiedSec, boundary - 1))
    }

    @Test
    fun `no overflow on far-future modification timestamps`() {
        // dateModifiedSec × 1000 must not wrap for any plausible epoch value.
        assertFalse(PreDecodeDedup.shouldSkip(dateModifiedSec = 4_102_444_800L /* year 2100 */, indexedAtMs = 1L))
    }
}
