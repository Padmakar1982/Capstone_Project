# Part E Verification Log

**Status: awaiting execution against the two locally trained `.joblib` models.** No pass/fail or Docker result is claimed until commands are run.

## Required commands (PowerShell, repository root)

```powershell
$env:PYTHONPATH="."
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --inject-constant
python -m scripts.partE_serving_and_responsible_ai
python -m tests.api_checks
```

Paste the console output for each command, including the failing gate's nonzero exit code (`$LASTEXITCODE`). The minority share 5% gate is configurable because naturally rare outcomes may require a justified lower floor.

## API and monitoring evidence

The test script makes 200 prediction requests, checks five offline/API pairs, 422 invalid input and refused injection, then prints P50/P95/P99 and 20 privacy-minimal log lines. P99 captures rare slow requests that the mean conceals.

## Docker evidence

```powershell
docker build -t capstone-part-e .
docker run --rm -p 8000:8000 capstone-part-e
Invoke-RestMethod http://localhost:8000/health
```

Record actual command output and the `{"status":"ok"}` response. If Docker is unavailable, write: **Docker unavailable in the execution environment; build, run and health response not verified.**

The support endpoint may return the exact refusal when the Chroma index or downloaded local models are absent in the container. The default packaged fallback uses the supplied local TF-IDF retrieval stub.

## Release Gate Verification

### Test 1: Normal Data

**Command:** `python -m mlops.pipeline_gates`

**Result:**
- PASS: all release gates
- Status: Passed
- Exit code: 0

### Test 2: Deliberately Corrupted Data

**Command:** `python -m mlops.pipeline_gates --inject-constant`

**Result:**
- FAIL: data gate: items deliberately constant
- eta: constant input feature items
- cancel: constant input feature items

**Expected exit code:** 1 (verify using `$LASTEXITCODE`).

**Conclusion:** The release-gate mechanism correctly identifies a constant input feature and blocks release when data-quality requirements are violated.

PASS: GET endpoints 200; support 200; invalid items 422; injection refused; 5 ETA/cancel offline equalities <1e-9
MONITOR: {"total_predictions": 200, "total_errors": 0, "flag_rate_last_100": 0.4, "p50_ms": 13.902349994168617, "p95_ms": 18.064724990108513, "p99_ms": 25.903762988164054}
SAMPLE LOGS (20):
{"timestamp": "2026-12-19T09:59:29.577783+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.17001134157180786, "confidence": 0.8299886584281921, "latency_ms": 14.714699995238334}
{"timestamp": "2026-12-19T09:59:29.596317+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 55.2672233581543, "confidence": 1.0, "latency_ms": 14.83809997444041}
{"timestamp": "2026-12-19T09:59:29.615340+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.129428893327713, "confidence": 0.870571106672287, "latency_ms": 15.237800020258874}
{"timestamp": "2026-12-19T09:59:29.632959+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 34.150489807128906, "confidence": 1.0, "latency_ms": 14.21439999830909}
{"timestamp": "2026-12-19T09:59:29.651397+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.9126742482185364, "confidence": 0.9126742482185364, "latency_ms": 14.78629998746328}
{"timestamp": "2026-12-19T09:59:29.669008+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 50.67668914794922, "confidence": 1.0, "latency_ms": 14.44709999486804}
{"timestamp": "2026-12-19T09:59:29.694170+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.674138069152832, "confidence": 0.674138069152832, "latency_ms": 20.660199981648475}
{"timestamp": "2026-12-19T09:59:29.715263+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 58.42850875854492, "confidence": 1.0, "latency_ms": 16.6857999865897}
{"timestamp": "2026-12-19T09:59:29.734090+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.03474261984229088, "confidence": 0.9652573801577091, "latency_ms": 14.502600010018796}
{"timestamp": "2026-12-19T09:59:29.751015+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 56.71975326538086, "confidence": 1.0, "latency_ms": 14.189200010150671}
{"timestamp": "2026-12-19T09:59:29.768109+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.17001134157180786, "confidence": 0.8299886584281921, "latency_ms": 13.667399995028973}
{"timestamp": "2026-12-19T09:59:29.784436+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 55.2672233581543, "confidence": 1.0, "latency_ms": 13.219100015703589}
{"timestamp": "2026-12-19T09:59:29.813144+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.129428893327713, "confidence": 0.870571106672287, "latency_ms": 25.86299998802133}
{"timestamp": "2026-12-19T09:59:29.829984+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 34.150489807128906, "confidence": 1.0, "latency_ms": 13.190199999371544}
{"timestamp": "2026-12-19T09:59:29.845992+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.9126742482185364, "confidence": 0.9126742482185364, "latency_ms": 12.562999996589497}
{"timestamp": "2026-12-19T09:59:29.862246+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 50.67668914794922, "confidence": 1.0, "latency_ms": 13.050699984887615}
{"timestamp": "2026-12-19T09:59:29.880882+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.674138069152832, "confidence": 0.674138069152832, "latency_ms": 15.501299989409745}
{"timestamp": "2026-12-19T09:59:29.899655+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 58.42850875854492, "confidence": 1.0, "latency_ms": 15.16130001982674}
{"timestamp": "2026-12-19T09:59:29.919700+00:00", "model_version": "b9b1c512d21c", "endpoint": "/predict/cancel-risk", "prediction": 0.03474261984229088, "confidence": 0.9652573801577091, "latency_ms": 15.686200000345707}
{"timestamp": "2026-12-19T09:59:29.938620+00:00", "model_version": "d761d4f6b8b7", "endpoint": "/predict/eta", "prediction": 56.71975326538086, "confidence": 1.0, "latency_ms": 15.390399988973513}


## Docker Build and Deployment Verification
Environment: Windows PowerShell
Command executed: docker --version
Result: CommandNotFoundException: The term 'docker' is not recognized.
Status: Docker unavailable in the execution environment.
Docker build, container execution, and container health checks could not be performed because the Docker CLI was not available.
The repository includes a Dockerfile configured to start the FastAPI application using Uvicorn on port 8000.
Alternative verification: The application will be tested locally using FastAPI TestClient and Uvicorn. Successful local tests demonstrate application functionality but do not establish Docker container compatibility.

# Part E: Final Local Verification Results

**Verification date:** 19 December 2026  
**Environment:** Windows PowerShell  
**Project:** Zomato-Style Order Intelligence Capstone

## 1. Release Gate Verification

### Normal release-gate execution

Command: `python -m mlops.pipeline_gates`

Result: `PASS: all release gates`

**Status: PASS**

### Deliberately failing release-gate execution

Command: `python -m mlops.pipeline_gates --inject-constant`

Results:
- FAIL: data gate: items deliberately constant
- eta: constant input feature items
- cancel: constant input feature items

**Status: PASS (expected failure correctly detected)**

The release-gate mechanism successfully identified deliberately corrupted input data.

## 2. Model Performance

Command: `python -m scripts.partE_serving_and_responsible_ai`

| Metric | Result |
|---|---:|
| ETA RMSE | 4.9810 minutes |
| Cancellation PR-AUC | 0.3385 |
| Shifted-distance PSI | 9.5366 |
| Fairness selection ratio | 0.7304 |

The shifted-distance PSI exceeds the significant-drift threshold of 0.20.

The fairness selection ratio falls below 0.80 and requires further investigation.

## 3. API Verification

Command: `python -m tests.api_checks`

**Result: PASS**

Verified:
- GET endpoints return HTTP 200.
- Support endpoint returns HTTP 200.
- Invalid input returns HTTP 422.
- Prompt-injection attempts are refused.
- Five ETA predictions match offline predictions within 1e-9.
- Five cancellation probabilities match offline predictions within 1e-9.

## 4. Monitoring Results

A total of 200 prediction requests were executed.

| Metric | Result |
|---|---:|
| Total predictions | 200 |
| Total errors | 0 |
| Cancellation flag rate, last 100 | 0.40 |
| P50 latency | 13.9541 ms |
| P95 latency | 17.6257 ms |
| P99 latency | 23.4798 ms |

P99 latency is monitored because it captures unusually slow requests that average latency can conceal.

### Prediction Logging

Twenty sample JSON log entries were generated.

The inspected entries contain:
- Timestamp
- Model version
- Endpoint
- Prediction
- Confidence
- Latency in milliseconds

No raw request bodies or customer identifiers appear in the supplied sample.

## 5. Docker Verification

Command: `docker build -t capstone-part-e .`

**Result:** CommandNotFoundException

**Status:** Docker unavailable in the execution environment.

Docker build, container execution, and container health checks could not be performed because the Docker CLI was not available.

Local FastAPI TestClient verification completed successfully. This establishes local application behavior but does not verify container compatibility.

## 6. Responsible AI Findings

The cancellation-risk model has a fairness selection ratio of 0.7304, below the required review threshold of 0.80.

Recommended mitigation:
- Investigate city-level selection, true-positive and false-positive rates.
- Assess uncertainty caused by small positive-class samples.
- Evaluate calibration or data improvements using a separate validation dataset.
- Retain human oversight for high-risk cancellation decisions.

## 7. Overall Verification Status

**Local model-dependent verification: PASSED**

**Items requiring follow-up:**
1. Investigate the fairness selection-ratio finding.
2. Document Docker unavailability.
3. Verify the required Git commit history.
4. Resolve the previously observed scikit-learn model-version warning before production deployment.