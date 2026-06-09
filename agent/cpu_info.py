"""
agent/cpu_info.py — detect CPU and cache info on Windows, Linux, macOS.
Pure Python, no shell scripts.
"""

from __future__ import annotations

import multiprocessing
import platform
import subprocess
import re


def detect() -> dict:
    info: dict = {
        "os":           platform.system(),
        "machine":      platform.machine(),
        "python":       platform.python_version(),
        "logical_cores": multiprocessing.cpu_count(),
    }

    system = platform.system()

    if system == "Windows":
        _detect_windows(info)
    elif system == "Linux":
        _detect_linux(info)
    elif system == "Darwin":
        _detect_macos(info)

    return info


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return r.stdout.strip()
    except Exception:
        return ""


def _detect_windows(info: dict):
    # wmic is available on all modern Windows
    out = _run(["wmic", "cpu", "get", "Name,NumberOfCores,NumberOfLogicalProcessors,L2CacheSize,L3CacheSize", "/format:csv"])
    for line in out.splitlines():
        if not line.strip() or line.startswith("Node"):
            continue
        parts = [p.strip() for p in line.split(",")]
        # CSV columns: Node,L2CacheSize,L3CacheSize,Name,NumberOfCores,NumberOfLogicalProcessors
        if len(parts) >= 6:
            try:
                info["cpu_model"]     = parts[3] if parts[3] else "unknown"
                info["physical_cores"]= int(parts[4]) if parts[4] else info["logical_cores"]
                info["l2_cache_kb"]   = int(parts[1]) if parts[1] else None
                info["l3_cache_kb"]   = int(parts[2]) if parts[2] else None
                break
            except (ValueError, IndexError):
                pass

    # Fallback via platform
    if "cpu_model" not in info:
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu_model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except Exception:
            info["cpu_model"] = platform.processor()


def _detect_linux(info: dict):
    out = _run(["lscpu"])
    for line in out.splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "Model name":
            info["cpu_model"] = v
        elif k == "L1d cache":
            info["l1d_cache"] = v
        elif k == "L2 cache":
            info["l2_cache"] = v
        elif k == "L3 cache":
            info["l3_cache"] = v
        elif k == "Core(s) per socket":
            try:
                info["physical_cores"] = int(v)
            except ValueError:
                pass


def _detect_macos(info: dict):
    for flag, key in [
        ("machdep.cpu.brand_string", "cpu_model"),
    ]:
        val = _run(["sysctl", "-n", flag])
        if val:
            info[key] = val

    for flag, key, divisor in [
        ("hw.l1dcachesize", "l1d_cache_kb", 1024),
        ("hw.l2cachesize",  "l2_cache_kb",  1024),
        ("hw.l3cachesize",  "l3_cache_kb",  1024),
    ]:
        val = _run(["sysctl", "-n", flag])
        try:
            info[key] = int(val) // divisor
        except (ValueError, TypeError):
            pass
