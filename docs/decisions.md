# Architecture Decision Records

## ADR-001: Saved preprocessing pipelines
- Context: Training-serving skew is possible when preprocessing differs.
- Decision: Load saved scikit-learn pipelines whose first step is `build_features` with frozen restaurant frequency counts.
- Consequence: Exact offline/API parity; requires trusted versioned artifacts.

## ADR-002: Threshold chosen on training predictions
- Context: False negatives cost INR 120 and false positives INR 15.
- Decision: Read `cancel_threshold.json` from Part B; do not tune against the Part E test set.
- Consequence: Operational costs are explicit; recalibration requires a controlled release.

## ADR-003: Privacy-minimal logs
- Context: Order and customer identifiers can expose individuals.
- Decision: Log only timestamp, endpoint, model version, prediction, confidence and latency.
- Consequence: Lower privacy exposure but reduced ability to trace individual orders.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Synthetic-to-production distribution shift | High | High | PSI/KS monitoring, controlled retraining |
| Inaccurate cancellation flags | Medium | High | Human oversight, fixed cost threshold |
| Prompt injection and unsupported policy answer | Medium | High | Two-level input guard, threshold refusal, output sanitizer |
| Pickle/joblib code execution | Low if trusted | Critical | Only load signed, trusted local model artifacts |
| Latency spikes | Medium | Medium | P99 monitoring and load tests |
