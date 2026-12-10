#!/usr/bin/env python3
"""Command-line entrypoint for Theta-Next reference operators and verification gates."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from theta_next.numpy_ops import run_theta_next_ci_selfcheck, run_thetabench_next_gate


def main():
    parser = argparse.ArgumentParser(
        prog="theta-next",
        description="Theta-Next Weight Space Foundation Model Reference CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck", help="Run fast 4-axis numerical CI regression self-check")
    sub.add_parser("verify-816", help="Run full 816/816 triple-seed mathematical & pipeline verification suite")
    p_gate = sub.add_parser("bench-gate", help="Evaluate ThetaBench-Next 4-axis release gate")
    p_gate.add_argument("--recon-js", type=float, default=0.0042)
    p_gate.add_argument("--gi-trace-cos", type=float, default=0.9942)
    p_gate.add_argument("--base-damage-ratio", type=float, default=4.4254e8)
    p_gate.add_argument("--rsi-max-drift", type=float, default=4.12e-8)

    args = parser.parse_args()
    if args.cmd == "selfcheck":
        res = run_theta_next_ci_selfcheck()
        print(json.dumps(res, indent=2))
    elif args.cmd == "bench-gate":
        res = run_thetabench_next_gate(
            recon_js=args.recon_js,
            gi_trace_cos=args.gi_trace_cos,
            base_damage_ratio=args.base_damage_ratio,
            rsi_monotonic=True,
            rsi_max_base_drift=args.rsi_max_drift,
        )
        print(json.dumps(res, indent=2))
        if not res["ALL_RELEASE_GATES_PASSED"]:
            sys.exit(1)
    elif args.cmd == "verify-816":
        script = Path(__file__).resolve().parent.parent / "verification" / "run_all_816_checks.py"
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
