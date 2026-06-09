"""
agent/tuner_agent.py — LLM-Driven Auto-Tuner Agent (Gemini)

Closed observe → reason → act loop:
  1. OBSERVE  : compile + profile current parameters
  2. REASON   : send observations to Gemini; get next parameters + rationale
  3. ACT      : apply new parameters, loop back

Stops when:
  - Gemini signals convergence, OR
  - max_iterations reached, OR
  - performance stalls for `patience` consecutive iterations
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import google.generativeai as genai

from agent.builder  import build
from agent.profiler import profile
from agent.cpu_info import detect as detect_cpu


# ──────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────

@dataclass
class TuningParams:
    tile_m:        int = 64
    tile_n:        int = 64
    tile_k:        int = 64
    unroll_factor: int = 4
    use_prefetch:  int = 1
    num_threads:   int = 1
    opt_level:     str = "O3"


@dataclass
class Observation:
    iteration: int
    params:    TuningParams
    profile:   dict[str, Any]
    build_ok:  bool
    error:     str = ""


@dataclass
class AgentState:
    history:     list[Observation] = field(default_factory=list)
    best_gflops: float             = 0.0
    best_params: TuningParams | None = None
    stall_count: int               = 0


# ──────────────────────────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert HPC performance engineer acting as an autonomous tuning agent for a C++ tiled matrix multiplication kernel running on Windows.

Your job: analyse performance observations from each iteration and choose the next set of tuning parameters most likely to improve throughput (GFLOPs/s).

## Tunable parameters and legal values
| Parameter      | Description                    | Legal values                              |
|----------------|--------------------------------|-------------------------------------------|
| tile_m         | Tile height (i-loop)           | 16, 32, 48, 64, 96, 128, 192, 256        |
| tile_n         | Tile width (j-loop)            | 16, 32, 48, 64, 96, 128, 192, 256        |
| tile_k         | Tile depth (k-loop)            | 16, 32, 48, 64, 96, 128, 192, 256        |
| unroll_factor  | Inner-loop unroll depth        | 1, 2, 4, 8                               |
| use_prefetch   | Software prefetch hints        | 0 (off), 1 (on)                          |
| num_threads    | OpenMP thread count            | 1 … logical_cores                        |
| opt_level      | Compiler optimisation flag     | O2, O3                                   |

## Reasoning principles
1. Cache reuse: tile_m × tile_k × 4B + tile_k × tile_n × 4B should fit in L1/L2 cache.
2. Parallelism: scale threads up when single-thread throughput plateaus.
3. Unrolling: wider unroll reduces loop overhead but increases register pressure.
4. Prefetch: helps if cache misses are high; may hurt on memory-saturated runs.
5. Every parameter change must be justified by the actual observed data — no generic advice.

## Response format (STRICT — machine-parsed)
Return ONLY valid JSON, no markdown, no prose outside the object:

{
  "reasoning": "<data-driven explanation, max 300 words>",
  "next_params": {
    "tile_m": <int>,
    "tile_n": <int>,
    "tile_k": <int>,
    "unroll_factor": <int>,
    "use_prefetch": <0|1>,
    "num_threads": <int>,
    "opt_level": "<O2|O3>"
  },
  "converged": <true|false>
}

Set converged=true only when further tuning is unlikely to improve GFLOPs by more than 2%.
"""


# ──────────────────────────────────────────────────────────────────
# Prompt builder
# ──────────────────────────────────────────────────────────────────

def _build_user_message(state: AgentState, cpu_info: dict) -> str:
    lines = [
        "## Hardware context",
        json.dumps(cpu_info, indent=2),
        "",
        "## Tuning history (all iterations so far)",
    ]

    for obs in state.history:
        lines.append(f"\n### Iteration {obs.iteration}")
        if not obs.build_ok:
            lines.append(f"  BUILD FAILED: {obs.error}")
            continue
        p = asdict(obs.params)
        t = obs.profile.get("timing", {})
        perf = obs.profile.get("perf", {})
        lines.append(f"  params        : {p}")
        lines.append(f"  gflops        : {t.get('gflops', 'n/a')}")
        lines.append(f"  avg_ms        : {t.get('avg_ms',  'n/a')}")
        lines.append(f"  correct       : {obs.profile.get('correct', '?')}")
        if perf.get("available"):
            lines.append(f"  cache_miss_r  : {perf.get('cache_miss_rate')}")
            lines.append(f"  branch_miss_r : {perf.get('branch_miss_rate')}")
            lines.append(f"  ipc           : {perf.get('ipc')}")
        else:
            lines.append("  perf counters : not available (timing-only)")

    lines.append(f"\n## Best so far")
    lines.append(f"  {state.best_gflops:.4f} GFLOPs/s — params: {asdict(state.best_params) if state.best_params else 'none'}")
    lines.append("\nChoose the next parameters to try.")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────
# LLM call
# ──────────────────────────────────────────────────────────────────

def _ask_llm(model: genai.GenerativeModel, state: AgentState, cpu_info: dict) -> dict:
    user_msg = _build_user_message(state, cpu_info)
    response = model.generate_content(user_msg)
    raw = response.text.strip()
    # Strip accidental markdown fences
    if raw.startswith("```"):
        raw = "\n".join(raw.splitlines()[1:])
    if raw.endswith("```"):
        raw = "\n".join(raw.splitlines()[:-1])
    return json.loads(raw)


# ──────────────────────────────────────────────────────────────────
# Main agent loop
# ──────────────────────────────────────────────────────────────────

def run_agent(
    matrix_size:    int  = 512,
    max_iterations: int  = 12,
    patience:       int  = 3,
    warmup:         int  = 2,
    trials:         int  = 5,
    log_path:       str  = "tuning_log.json",
) -> AgentState:

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("ERROR: GEMINI_API_KEY environment variable not set.\n"
                 "Run:  set GEMINI_API_KEY=your-gemini-api-key")

    genai.configure(api_key=api_key)
    model    = genai.GenerativeModel(
        model_name        = "gemini-2.5-flash",
        system_instruction = SYSTEM_PROMPT,
    )
    cpu_info = detect_cpu()
    state    = AgentState()
    log: list[dict] = []

    sep = "=" * 60
    print(f"\n{sep}")
    print("  LLM Matrix Multiplication Auto-Tuner")
    print(f"  Matrix  : {matrix_size}x{matrix_size}  float32")
    print(f"  Iters   : {max_iterations}   Patience: {patience}")
    print(f"  CPU     : {cpu_info.get('cpu_model', 'unknown')}")
    print(f"  Cores   : {cpu_info.get('logical_cores', '?')} logical")
    print(f"{sep}\n")

    current = TuningParams()

    for iteration in range(max_iterations):
        print(f"== Iteration {iteration} {'='*44}")
        print(f"   Params : {asdict(current)}")

        # ── OBSERVE ──────────────────────────────────────────────
        ok, build_msg = build(asdict(current))
        print(f"   Build  : {'OK' if ok else 'FAILED — ' + build_msg}")

        obs_profile: dict = {}
        gflops = 0.0

        if ok:
            obs_profile = profile(asdict(current), matrix_size, warmup, trials)
            err = obs_profile.get("error")
            if err:
                print(f"   Profile error: {err}")
            else:
                gflops  = obs_profile.get("timing", {}).get("gflops", 0.0)
                avg_ms  = obs_profile.get("timing", {}).get("avg_ms",  0.0)
                correct = obs_profile.get("correct", "?")
                print(f"   Perf   : {gflops:.4f} GFLOPs/s  |  {avg_ms:.1f} ms  |  correct={correct}")

                if gflops > state.best_gflops:
                    state.best_gflops = gflops
                    state.best_params = current
                    state.stall_count = 0
                    print("   * New best!")
                else:
                    state.stall_count += 1
                    print(f"   Stall : {state.stall_count}/{patience}")

        obs = Observation(
            iteration = iteration,
            params    = current,
            profile   = obs_profile,
            build_ok  = ok,
            error     = build_msg if not ok else "",
        )
        state.history.append(obs)

        log_entry = {
            "iteration": iteration,
            "params":    asdict(current),
            "build_ok":  ok,
            "profile":   obs_profile,
        }
        log.append(log_entry)

        # ── Early stop ───────────────────────────────────────────
        if state.stall_count >= patience and iteration > 0:
            print(f"\n   Patience exhausted — stopping.")
            break

        # ── REASON ───────────────────────────────────────────────
        print("   Asking LLM for next parameters...", flush=True)
        try:
            llm_resp = _ask_llm(model, state, cpu_info)
        except Exception as exc:
            print(f"   LLM error: {exc} — retrying with same params")
            time.sleep(5)
            continue

        reasoning  = llm_resp.get("reasoning", "")
        converged  = llm_resp.get("converged", False)
        next_p     = llm_resp.get("next_params", {})

        short_reason = reasoning[:220] + ("..." if len(reasoning) > 220 else "")
        print(f"   LLM    : {short_reason}")

        log[-1]["llm_reasoning"]   = reasoning
        log[-1]["llm_next_params"] = next_p

        if converged:
            print("\n   * LLM signals convergence.")
            break

        # -- ACT --------------------------------------------------
        try:
            current = TuningParams(
                tile_m        = int(next_p.get("tile_m",        current.tile_m)),
                tile_n        = int(next_p.get("tile_n",        current.tile_n)),
                tile_k        = int(next_p.get("tile_k",        current.tile_k)),
                unroll_factor = int(next_p.get("unroll_factor", current.unroll_factor)),
                use_prefetch  = int(next_p.get("use_prefetch",  current.use_prefetch)),
                num_threads   = int(next_p.get("num_threads",   current.num_threads)),
                opt_level     = str(next_p.get("opt_level",     current.opt_level)),
            )
        except (KeyError, ValueError) as exc:
            print(f"   Bad LLM params ({exc}) — keeping current params.")

        print()

    # ── Final summary ─────────────────────────────────────────────
    print(f"\n{sep}")
    print("  TUNING COMPLETE")
    print(f"  Best GFLOPs : {state.best_gflops:.4f}")
    if state.best_params:
        print(f"  Best params : {asdict(state.best_params)}")
    print(f"  Iterations  : {len(state.history)}")
    print(f"{sep}\n")

    # Write log
    try:
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)
        print(f"Full log -> {log_path}")
    except OSError as e:
        print(f"Could not write log: {e}")

    return state
