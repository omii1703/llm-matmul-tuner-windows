#!/usr/bin/env python3
"""
run_tuner.py — CLI entry point for the LLM auto-tuner.

Usage (Windows Command Prompt):
    python run_tuner.py
    python run_tuner.py --size 512 --iters 12
    python run_tuner.py --size 1024 --iters 15 --patience 4

Usage (PowerShell):
    python run_tuner.py --size 512 --iters 12 --log my_log.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agent.tuner_agent import run_agent
from agent.compare     import run_comparison
from dataclasses       import asdict


def main():
    parser = argparse.ArgumentParser(
        description="LLM-Driven Auto-Tuner for Matrix Multiplication (Windows)"
    )
    parser.add_argument("--size",     type=int, default=512,
                        help="Matrix size N for NxN multiplication (default: 512)")
    parser.add_argument("--iters",    type=int, default=12,
                        help="Max tuning iterations (default: 12)")
    parser.add_argument("--patience", type=int, default=3,
                        help="Stop after N non-improving iterations (default: 3)")
    parser.add_argument("--warmup",   type=int, default=2,
                        help="Warmup runs before timing (default: 2)")
    parser.add_argument("--trials",   type=int, default=5,
                        help="Timed trial runs per measurement (default: 5)")
    parser.add_argument("--log",      type=str, default="tuning_log.json",
                        help="JSON log output file (default: tuning_log.json)")
    parser.add_argument("--compare",  action="store_true",
                        help="Run baseline comparison after tuning")
    args = parser.parse_args()

    state = run_agent(
        matrix_size    = args.size,
        max_iterations = args.iters,
        patience       = args.patience,
        warmup         = args.warmup,
        trials         = args.trials,
        log_path       = args.log,
    )

    if args.compare and state.best_params:
        run_comparison(
            best_params  = asdict(state.best_params),
            matrix_size  = args.size,
            warmup       = 3,
            trials       = 10,
        )


if __name__ == "__main__":
    main()
