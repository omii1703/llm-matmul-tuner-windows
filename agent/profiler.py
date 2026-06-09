"""
agent/profiler.py — run the matmul binary and collect performance observations.

Works on Windows, Linux, and macOS.
Uses Python's time.perf_counter for timing (no shell or perf required).
On Linux, optionally wraps with `perf stat` for hardware counters.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IS_WINDOWS   = platform.system() == "Windows"
IS_LINUX     = platform.system() == "Linux"


def _binary_path() -> Path:
    name = "matmul.exe" if IS_WINDOWS else "matmul"
    return PROJECT_ROOT / "build" / name


def _run_binary(args: list[str], timeout: int = 120) -> tuple[int, str, str]:
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=timeout
    )
    return result.returncode, result.stdout, result.stderr


def _parse_timing_line(line: str) -> dict | None:
    """Parse the single-line output from matmul binary."""
    parts = line.strip().split()
    if len(parts) < 10:
        return None
    try:
        return {
            "matrix_size":   int(parts[0]),
            "threads":       int(parts[1]),
            "tile_m":        int(parts[2]),
            "tile_n":        int(parts[3]),
            "tile_k":        int(parts[4]),
            "unroll_factor": int(parts[5]),
            "use_prefetch":  int(parts[6]),
            "gflops":        float(parts[7]),
            "avg_ms":        float(parts[8]),
            "correct":       parts[9],
        }
    except (ValueError, IndexError):
        return None


def _collect_windows_counters() -> dict:
    """
    On Windows, use wmic to get basic CPU info.
    No hardware perf counters available without ETW — return empty.
    """
    return {"available": False}


def _collect_perf_counters(binary: Path, n: int, threads: int) -> dict:
    """Linux only: run `perf stat` for one trial to get hardware counters."""
    try:
        result = subprocess.run(
            [
                "perf", "stat",
                "-e", "cache-misses,cache-references,branch-misses,branches,instructions,cycles",
                str(binary), str(n), str(threads), "1", "1"
            ],
            capture_output=True, text=True, timeout=60
        )
        combined = result.stdout + result.stderr

        def extract(pattern: str) -> float | None:
            m = re.search(pattern, combined)
            if m:
                return float(m.group(1).replace(",", ""))
            return None

        cache_miss = extract(r"([\d,]+)\s+cache-misses")
        cache_ref  = extract(r"([\d,]+)\s+cache-references")
        br_miss    = extract(r"([\d,]+)\s+branch-misses")
        br_total   = extract(r"([\d,]+)\s+branches")
        instr      = extract(r"([\d,]+)\s+instructions")
        cycles     = extract(r"([\d,]+)\s+cycles")

        cmr = round(cache_miss / cache_ref, 4) if cache_miss and cache_ref and cache_ref > 0 else None
        bmr = round(br_miss / br_total, 4)     if br_miss   and br_total  and br_total  > 0 else None
        ipc = round(instr    / cycles,   4)    if instr     and cycles    and cycles    > 0 else None

        return {
            "available":        True,
            "cache_miss_rate":  cmr,
            "branch_miss_rate": bmr,
            "ipc":              ipc,
        }
    except Exception:
        return {"available": False}


def profile(params: dict, matrix_size: int, warmup: int = 2, trials: int = 5) -> dict:
    """
    Run the compiled binary and return an observation dict.
    params must contain: tile_m, tile_n, tile_k, unroll_factor, use_prefetch, num_threads
    """
    binary = _binary_path()
    if not binary.exists():
        return {"error": "Binary not found — compile first"}

    threads = params.get("num_threads", 1)
    cmd = [str(binary), str(matrix_size), str(threads), str(warmup), str(trials)]

    try:
        rc, stdout, stderr = _run_binary(cmd)
    except subprocess.TimeoutExpired:
        return {"error": "Binary timed out"}
    except Exception as e:
        return {"error": str(e)}

    if rc != 0 or not stdout.strip():
        return {"error": stderr or "Binary produced no output"}

    parsed = _parse_timing_line(stdout.strip().splitlines()[-1])
    if not parsed:
        return {"error": f"Could not parse output: {stdout!r}"}

    result = {
        "matrix_size": parsed["matrix_size"],
        "threads":     parsed["threads"],
        "params": {
            "tile_m":        parsed["tile_m"],
            "tile_n":        parsed["tile_n"],
            "tile_k":        parsed["tile_k"],
            "unroll_factor": parsed["unroll_factor"],
            "use_prefetch":  parsed["use_prefetch"],
        },
        "timing": {
            "avg_ms": parsed["avg_ms"],
            "gflops": parsed["gflops"],
        },
        "correct": parsed["correct"],
    }

    # Hardware counters (Linux only)
    if IS_LINUX:
        result["perf"] = _collect_perf_counters(binary, matrix_size, threads)
    else:
        result["perf"] = {"available": False}

    return result
