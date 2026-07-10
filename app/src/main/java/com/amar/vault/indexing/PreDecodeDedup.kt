package com.amar.vault.indexing

/**
 * Sprint S2 — Solution-2 Phase 7: cheap identity dedup BEFORE full bitmap decode.
 *
 * The bulk path deliberately runs with `dedupAgainstIndexed = false` so the pipeline's
 * pHash check stays the authority on *visual* duplicates. But a no-op rescan then pays a
 * full-resolution decode for every already-indexed photo just to reject it via pHash.
 * This gate skips the decode only when there is positive evidence the exact same content
 * was already indexed:
 *
 *   - the candidate's URI has an indexed row, AND
 *   - MediaStore says the file was last modified comfortably BEFORE that row was written.
 *
 * Everything else — unknown modification time, modified files, moved files (new URI),
 * duplicate copies (different URI) — falls through to the unchanged decode + pHash path.
 * Identity dedup here is strictly separate from (and weaker than) visual-similarity dedup:
 * it can only skip what pHash would have skipped anyway, never new or changed content.
 *
 * Pure math (no Android types) so the never-skip-changed-content contract is host-testable.
 */
object PreDecodeDedup {

    /**
     * Safety margin against the in-flight-modification race: a file modified between the
     * decode and the Room write of its original indexing run has DATE_MODIFIED ≤ the row
     * timestamp even though the indexed text is stale (from the pre-modification pixels).
     * A stale skip is possible only when the modification landed more than [SAFETY_MARGIN_MS]
     * before the row write — i.e. only if one image took longer than the margin to index.
     * Post-E4, a single image is bounded to tens of seconds (Tesseract 20s watchdog, input
     * caps), so 120s carries multi-× headroom. Kept as small as safely possible because a
     * too-large margin permanently disqualifies photos indexed shortly after capture (the
     * margin compares two FIXED timestamps — it never relaxes with age).
     */
    const val SAFETY_MARGIN_MS = 120 * 1000L

    /**
     * @param dateModifiedSec MediaStore DATE_MODIFIED (epoch seconds); ≤ 0 = unknown → never skip.
     * @param indexedAtMs     timestamp of the indexed row for this URI, or null when none exists.
     */
    fun shouldSkip(dateModifiedSec: Long, indexedAtMs: Long?): Boolean {
        if (indexedAtMs == null) return false
        if (dateModifiedSec <= 0) return false
        return dateModifiedSec * 1000L + SAFETY_MARGIN_MS <= indexedAtMs
    }
}
