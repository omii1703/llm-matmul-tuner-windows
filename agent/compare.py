"""
agent/compare.py — compare naive baseline vs tuned result.

Pure Python. No shell scripts. Works on Windows.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict

from agent.builder  import build
from agent.profiler import profile


def run_comparison(
    best_params:  dict,
    matrix_size:  int = 512,
    warmup:       int = 3,
    trials:       int = 10,
) -> dict:
    """
    Build + profile two configurations:
      1. Naive baseline  (tile=64, unroll=1, no prefetch, 1 thread, O2)
      2. Tuned result    (best_params from agent run)

    Returns a dict with both results.
    """
    sep = "=" * 50

    print(f"\n{sep}")
    print("  Baseline vs Tuned Comparison")
    print(f"  Matrix size : {matrix_size}x{matrix_size}")
    print(f"{sep}\n")

    naive_params = {
        "tile_m":        64,
        "tile_n":        64,
        "tile_k":        64,
        "unroll_factor": 1,
        "use_prefetch":  0,
        "num_threads":   1,
        "opt_level":     "O2",
    }

    # ── Naive ─────────────────────────────────────────────────────
    print("[1/2] Building naive baseline...")
    ok, msg = build(naive_params)
    if not ok:
        print(f"  Build failed: {msg}")
        naive_result = {"error": msg}
    else:
        naive_result = profile(naive_params, matrix_size, warmup, trials)
        t = naive_result.get("timing", {})
        print(f"  GFLOPs/s : {t.get('gflops', 'n/a')}")
        print(f"  Avg ms   : {t.get('avg_ms',  'n/a')}")

    # ── Tuned ─────────────────────────────────────────────────────
    print("\n[2/2] Building tuned configuration...")
    ok, msg = build(best_params)
    if not ok:
        print(f"  Build failed: {msg}")
        tuned_result = {"error": msg}
    else:
        tuned_result = profile(best_params, matrix_size, warmup, trials)
        t = tuned_result.get("timing", {})
        print(f"  GFLOPs/s : {t.get('gflops', 'n/a')}")
        print(f"  Avg ms   : {t.get('avg_ms',  'n/a')}")

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  Summary")
    print(f"  {'Variant':<22} {'GFLOPs/s':>10} {'Avg ms':>10}")
    print(f"  {'-'*44}")

    naive_gflops = naive_result.get("timing", {}).get("gflops", 0.0)
    tuned_gflops = tuned_result.get("timing", {}).get("gflops", 0.0)
    naive_ms     = naive_result.get("timing", {}).get("avg_ms",  0.0)
    tuned_ms     = tuned_result.get("timing", {}).get("avg_ms",  0.0)

    print(f"  {'Naive baseline':<22} {naive_gflops:>10.4f} {naive_ms:>10.1f}")
    print(f"  {'Tuned (LLM)':<22} {tuned_gflops:>10.4f} {tuned_ms:>10.1f}")

    if naive_gflops > 0 and tuned_gflops > 0:
        speedup = tuned_gflops / naive_gflops
        print(f"\n  Speedup : {speedup:.2f}x")
    print(f"{sep}\n")

    return {
        "naive": naive_result,
        "tuned": tuned_result,
    }
