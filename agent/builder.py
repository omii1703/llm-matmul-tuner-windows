"""
agent/builder.py — compile matmul.cpp with given tuning parameters.

Works on Windows (MinGW g++ or MSVC cl.exe) and Linux/macOS.
No shell scripts required.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_FILE     = PROJECT_ROOT / "src" / "matmul.cpp"
BUILD_DIR    = PROJECT_ROOT / "build"
IS_WINDOWS   = platform.system() == "Windows"


def _find_compiler() -> tuple[str, str]:
    """
    Returns (compiler_path, compiler_type) where type is 'gcc' or 'msvc'.
    Searches PATH for g++/mingw, then falls back to MSVC cl.exe.
    """
    # Prefer g++ / MinGW
    for name in ("g++", "g++.exe", "x86_64-w64-mingw32-g++"):
        path = shutil.which(name)
        if path:
            return path, "gcc"

    # Try cl.exe (MSVC)
    if IS_WINDOWS:
        cl = shutil.which("cl")
        if cl:
            return cl, "msvc"

        # Common Visual Studio locations
        vs_paths = [
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
            r"C:\Program Files\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC",
            r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC",
        ]
        for base in vs_paths:
            if os.path.isdir(base):
                versions = sorted(os.listdir(base), reverse=True)
                if versions:
                    cl_candidate = os.path.join(base, versions[0], "bin", "Hostx64", "x64", "cl.exe")
                    if os.path.exists(cl_candidate):
                        return cl_candidate, "msvc"

    raise RuntimeError(
        "No C++ compiler found.\n"
        "Install MinGW-w64: https://github.com/niXman/mingw-builds-binaries/releases\n"
        "  -> Download x86_64-*-release-*-seh-*-msvcrt-*.7z, extract, add bin/ to PATH.\n"
        "Or install Visual Studio with C++ workload."
    )


def _gcc_command(compiler: str, params: dict, out_path: Path) -> list[str]:
    opt = params.get("opt_level", "O3")
    cmd = [
        compiler,
        "-std=c++17",
        f"-{opt}",
        "-ffast-math",
        "-fopenmp",
        f"-DTILE_M={params['tile_m']}",
        f"-DTILE_N={params['tile_n']}",
        f"-DTILE_K={params['tile_k']}",
        f"-DUNROLL_FACTOR={params['unroll_factor']}",
        f"-DUSE_PREFETCH={params['use_prefetch']}",
        str(SRC_FILE),
        "-o", str(out_path),
    ]
    # -march=native not always supported on older MinGW; try it, skip on failure
    return cmd


def _msvc_command(compiler: str, params: dict, out_path: Path) -> list[str]:
    opt = "/O2"  # MSVC has /O1 and /O2; map O3→O2
    cmd = [
        compiler,
        "/std:c++17",
        opt,
        "/fp:fast",
        "/openmp",
        f"/DTILE_M={params['tile_m']}",
        f"/DTILE_N={params['tile_n']}",
        f"/DTILE_K={params['tile_k']}",
        f"/DUNROLL_FACTOR={params['unroll_factor']}",
        f"/DUSE_PREFETCH={params['use_prefetch']}",
        str(SRC_FILE),
        f"/Fe:{out_path}",
        "/EHsc",
        "/nologo",
    ]
    return cmd


def build(params: dict) -> tuple[bool, str]:
    """
    Compile matmul.cpp with the given params dict.
    Returns (success: bool, message: str).
    """
    BUILD_DIR.mkdir(exist_ok=True)
    out_name = "matmul.exe" if IS_WINDOWS else "matmul"
    out_path = BUILD_DIR / out_name

    try:
        compiler, ctype = _find_compiler()
    except RuntimeError as e:
        return False, str(e)

    if ctype == "gcc":
        cmd = _gcc_command(compiler, params, out_path)
    else:
        cmd = _msvc_command(compiler, params, out_path)

    # First attempt with -march=native (GCC only)
    result = subprocess.run(cmd, capture_output=True, text=True)

    # If march=native failed (older MinGW), retry without it
    if result.returncode != 0 and ctype == "gcc" and "-march=native" in cmd:
        cmd = [c for c in cmd if c != "-march=native"]
        result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        return False, (result.stdout + result.stderr).strip()

    return True, f"Compiled OK with {ctype} ({Path(compiler).name})"
