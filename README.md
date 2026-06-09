# LLM-Driven Auto-Tuner for Matrix Multiplication

An autonomous agent that tunes a C++ tiled matrix multiplication kernel by iteratively
compiling, profiling, and asking an LLM (Gemini) what parameters to try next.

**100% Windows native — no WSL, no bash, no Linux tools required.**

---

## How it works

```
┌──────────────────────────────────────────────────────────┐
│                     Agent Loop                           │
│                                                          │
│  ┌─────────┐      ┌──────────────┐      ┌───────────┐   │
│  │ OBSERVE │  →   │    REASON    │  →   │    ACT    │   │
│  │         │      │              │      │           │   │
│  │ compile │      │ Gemini API   │      │ new params│   │
│  │ + time  │      │ sees full    │      │ → repeat  │   │
│  │ binary  │      │ history      │      │           │   │
│  └─────────┘      └──────────────┘      └───────────┘   │
│                                                          │
│  Stops: converged | max_iters | patience exceeded        │
└──────────────────────────────────────────────────────────┘
```

---

## Prerequisites

### 1. Python 3.9+
Download from https://www.python.org/downloads/

> During installation, check **"Add Python to PATH"**

### 2. MinGW-w64 (C++ compiler)

1. Go to: https://github.com/niXman/mingw-builds-binaries/releases
2. Download the latest file named like:
   `x86_64-14.2.0-release-posix-seh-msvcrt-rt_v12-rev0.7z`
3. Extract it to `C:\mingw64`
4. Add `C:\mingw64\bin` to your PATH:
   - Press `Win + S`, search **"Environment Variables"**
   - Click **"Edit the system environment variables"**
   - Click **"Environment Variables"**
   - Under **User variables**, select **Path** → **Edit** → **New**
   - Add: `C:\mingw64\bin`
   - Click OK on all dialogs
5. Open a **new** Command Prompt and verify: `g++ --version`

### 3. Gemini API key
Get one at https://aistudio.google.com

---

## Setup (one time)

Open **Command Prompt** in the project folder and run:

```bat
setup.bat
```

This will:
- Check Python and g++ are installed
- Create a Python virtual environment
- Install the `google-generativeai` package

---

## Running the tuner

### Option A — using run.bat (easiest)

```bat
REM Set your API key first (once per session)
set GEMINI_API_KEY=your-gemini-api-key

REM Run with defaults (512x512, 12 iterations)
run.bat

REM Run with custom options
run.bat --size 512 --iters 12 --compare
```

### Option B — manual

```bat
set GEMINI_API_KEY=your-gemini-api-key
.venv\Scripts\activate
python run_tuner.py --size 512 --iters 12 --log my_log.json
```

### All options

| Flag | Default | Description |
|---|---|---|
| `--size N` | 512 | Matrix size (NxN, float32) |
| `--iters N` | 12 | Max tuning iterations |
| `--patience N` | 3 | Stop after N non-improving iters |
| `--warmup N` | 2 | Warmup runs before timing |
| `--trials N` | 5 | Timed runs per measurement |
| `--log FILE` | tuning_log.json | JSON output log path |
| `--compare` | off | Run baseline comparison after tuning |

---

## Project layout

```
llm-matmul-tuner/
├── src/
│   └── matmul.cpp          C++ kernel with compile-time tuning knobs
├── agent/
│   ├── __init__.py
│   ├── builder.py          Compiles matmul.cpp (MinGW or MSVC, pure Python)
│   ├── profiler.py         Runs binary, collects timing (pure Python)
│   ├── cpu_info.py         Detects CPU/cache info on Windows (pure Python)
│   ├── tuner_agent.py      Observe → Reason → Act loop
│   └── compare.py          Naive vs tuned comparison
├── run_tuner.py            Main CLI entry point
├── setup.bat               One-click Windows setup
├── run.bat                 One-click run
├── requirements.txt
├── README.md
├── REPORT.md
└── LICENSE
```

---

## Tunable parameters

| Parameter | Description | Values |
|---|---|---|
| `tile_m` | Tile height (i-loop) | 16, 32, 48, 64, 96, 128, 192, 256 |
| `tile_n` | Tile width (j-loop) | 16, 32, 48, 64, 96, 128, 192, 256 |
| `tile_k` | Tile depth (k-loop) | 16, 32, 48, 64, 96, 128, 192, 256 |
| `unroll_factor` | Inner-loop unroll | 1, 2, 4, 8 |
| `use_prefetch` | Software prefetch | 0 (off), 1 (on) |
| `num_threads` | OpenMP threads | 1 … logical cores |
| `opt_level` | Compiler flag | O2, O3 |

---

## Sample output

```
============================================================
  LLM Matrix Multiplication Auto-Tuner
  Matrix  : 512x512  float32
  Iters   : 12   Patience: 3
  CPU     : Intel(R) Core(TM) i7-12700H @ 2.30GHz
  Cores   : 20 logical
============================================================

── Iteration 0 ──────────────────────────────────────────────
   Params : {tile_m: 64, tile_n: 64, tile_k: 64, unroll_factor: 4, ...}
   Build  : OK
   Perf   : 6.2134 GFLOPs/s  |  43.4 ms  |  correct=OK
   Asking LLM for next parameters...
   LLM    : Cache pressure is high with 64x64 tiles. Increasing tile_k to 128
            will improve B-matrix reuse. Also scaling to 4 threads since
            single-thread throughput is baseline...

── Iteration 1 ──────────────────────────────────────────────
   Params : {tile_m: 64, tile_n: 128, tile_k: 128, unroll_factor: 4, num_threads: 4, ...}
   Build  : OK
   Perf   : 18.4421 GFLOPs/s  |  14.6 ms  |  correct=OK
   ✓ New best!
...
```

---

## Cost estimate

Each tuning run (12 iterations) uses roughly 15,000–20,000 tokens total with Gemini 2.5 Flash.
Using Gemini 2.5 Flash, this is extremely cheap or within the free tier.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `g++ not found` | Add `C:\mingw64\bin` to PATH, reopen terminal |
| `GEMINI_API_KEY not set` | `set GEMINI_API_KEY=your-gemini-api-key` |
| `Build FAILED: -fopenmp` | Your MinGW may lack OpenMP; get the `posix` threading variant |
| `ModuleNotFoundError: google-generativeai` | Run `setup.bat` or `.venv\Scripts\activate` then `pip install -r requirements.txt` |
| Slow compile (15–20s) | Normal for MinGW on Windows; each iteration recompiles with new flags |
