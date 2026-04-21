## Lesson 1 — iterations 1-11
**Pattern**: Per-row adaptive quantization (Lloyd-Max)
**Why it worked**: Scaling from batch-shared quantization to per-row adaptivity captures vector-specific statistics much better, especially when vectors are rotated unit-norm. Lloyd-Max optimization iteratively finds the MSE-optimal scalar centroids and thresholds for the actual distribution of each row.
**Conditions**: Use when vector dimensions are large enough (e.g., d=128) to have stable per-row statistics, but small enough that per-row overhead is acceptable.
**Anti-pattern**: Simple equi-probable percentile binning (percentiles) is much worse than linear/Lloyd-Max because it creates massive error in the tails by forcing 12.5% of data into the outermost bins.
**Metric delta**: -0.000232611062 (40.3% improvement from baseline)
