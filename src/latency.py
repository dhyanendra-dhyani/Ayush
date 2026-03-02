"""
latency.py — Measure CPU inference latency for each best model.
"""

import os
import time
import numpy as np
import pandas as pd


ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")


def measure_latency(model, X_sample: pd.DataFrame, model_name: str, n_rows: int = 1000):
    """
    Measure inference latency (ms/row) on CPU.
    Returns dict with timing info.
    """
    # Prepare data: tile to get n_rows
    if len(X_sample) < n_rows:
        n_repeats = (n_rows // len(X_sample)) + 1
        X_bench = pd.concat([X_sample] * n_repeats, ignore_index=True).head(n_rows)
    else:
        X_bench = X_sample.head(n_rows)

    # Ensure text cols are strings
    for c in X_bench.columns:
        if X_bench[c].dtype == object:
            X_bench[c] = X_bench[c].astype(str).fillna("")

    # Warmup
    try:
        model.predict(X_bench.head(10))
    except Exception:
        pass

    # Timed runs
    times = []
    for _ in range(3):
        start = time.perf_counter()
        model.predict(X_bench)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    avg_total = np.mean(times)
    ms_per_row = (avg_total / n_rows) * 1000

    result = {
        "model": model_name,
        "n_rows": n_rows,
        "total_seconds": round(avg_total, 4),
        "ms_per_row": round(ms_per_row, 4),
        "throughput_rows_per_sec": round(n_rows / avg_total, 1),
    }

    print(f"[LATENCY] {model_name}: {ms_per_row:.3f} ms/row "
          f"({result['throughput_rows_per_sec']:.0f} rows/sec)")
    return result


def save_latency_results(results: list[dict]):
    """Save latency results to CSV."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df = pd.DataFrame(results)
    path = os.path.join(ARTIFACTS_DIR, "latency.csv")
    df.to_csv(path, index=False)
    print(f"[LATENCY] Results → {path}")
    return path


if __name__ == "__main__":
    print("Run via run_all.py")
