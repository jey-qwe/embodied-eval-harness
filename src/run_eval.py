"""Sweep script: PD controller x delay fault -> survival metrics (v0.1 MVP)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Ensure sibling imports work when invoked as `python src/run_eval.py`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from controllers import make_pd
from env_cartpole import CartPoleEnv
from faults import DelayFault


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CartPole PD delay fault sweep (v0.1 MVP)")
    parser.add_argument(
        "--controller",
        type=str,
        default="both",
        choices=["stiff", "compliant", "both"],
        help="Controller preset to evaluate ('stiff', 'compliant', or 'both').",
    )
    parser.add_argument(
        "--delay_ms_list",
        type=str,
        default="0,20,40,60,80,100,120,140,160,180,200",
        help="Comma-separated list of delay values in ms.",
    )
    parser.add_argument("--n_episodes", type=int, default=20, help="Episodes per condition.")
    parser.add_argument("--max_steps", type=int, default=500, help="Max steps per episode.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="results/eval_results.jsonl",
        help="Path to append episode-level JSONL records.",
    )
    parser.add_argument(
        "--save_plot",
        action="store_true",
        help="Save survival_vs_delay.png plot under results/.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast sanity check: 1 episode, stiff only, delay=0 and delay=100.",
    )
    return parser.parse_args()


def evaluate_condition(
    controller_name: str,
    delay_ms: float,
    n_episodes: int,
    max_steps: int,
    base_seed: int,
    dt: float = 0.01,
) -> tuple[list[dict], dict]:
    stiff = controller_name == "stiff"
    env = CartPoleEnv(dt=dt, max_steps=max_steps)
    fault = DelayFault(delay_ms=delay_ms, jitter_ms=0.0, dt=dt, seed=base_seed)

    records: list[dict] = []
    try:
        for ep in range(n_episodes):
            ep_seed = base_seed + ep
            controller = make_pd(stiff=stiff)
            obs = env.reset(seed=ep_seed)
            fault.reset()

            done = False
            info = {"steps": 0, "theta": float(obs[2]), "x": float(obs[0])}
            for _ in range(max_steps):
                obs_delayed = fault.apply(obs)
                force = controller.act(obs_delayed)
                obs, done, info = env.step(force)
                if done:
                    break

            survived = bool((not done) or abs(info["theta"]) < 0.5)
            records.append(
                {
                    "controller": controller_name,
                    "delay_ms": float(delay_ms),
                    "episode": int(ep),
                    "seed": int(ep_seed),
                    "survived": survived,
                    "survival_time": int(info["steps"]),
                    "final_theta": float(info["theta"]),
                    "final_x": float(info["x"]),
                }
            )
    finally:
        env.close()

    success_rate = float(np.mean([r["survived"] for r in records]))
    mean_survival_time = float(np.mean([r["survival_time"] for r in records]))
    summary = {
        "controller": controller_name,
        "delay_ms": float(delay_ms),
        "success_rate": success_rate,
        "mean_survival_time": mean_survival_time,
    }
    return records, summary


def save_plot(summaries: list[dict], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    by_ctrl: dict[str, list[dict]] = {}
    for row in summaries:
        by_ctrl.setdefault(row["controller"], []).append(row)

    plt.figure(figsize=(8, 5))
    for ctrl, rows in sorted(by_ctrl.items()):
        rows_sorted = sorted(rows, key=lambda r: r["delay_ms"])
        delays = [r["delay_ms"] for r in rows_sorted]
        rates = [r["success_rate"] for r in rows_sorted]
        plt.plot(delays, rates, marker="o", label=ctrl)

    plt.xlabel("Observation delay (ms)")
    plt.ylabel("Success rate")
    plt.title("CartPole PD Survival Rate vs Observation Delay (v0.1 MVP)")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved plot: {out_path}")


def main() -> None:
    args = parse_args()

    if args.smoke:
        controllers = ["stiff"]
        delays = [0.0, 100.0]
        n_episodes = 1
    else:
        controllers = (
            ["stiff", "compliant"] if args.controller == "both" else [args.controller]
        )
        delays = [float(x.strip()) for x in args.delay_ms_list.split(",") if x.strip()]
        n_episodes = args.n_episodes

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    header = f"{'controller':<10} | {'delay_ms':>8} | {'success_rate':>12} | {'mean_survival_time':>18}"
    print(header)
    print("-" * len(header))

    summaries: list[dict] = []
    with open(output_path, "a", encoding="utf-8") as fh:
        for ctrl in controllers:
            for delay_ms in delays:
                records, summary = evaluate_condition(
                    controller_name=ctrl,
                    delay_ms=delay_ms,
                    n_episodes=n_episodes,
                    max_steps=args.max_steps,
                    base_seed=args.seed,
                )
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
                summaries.append(summary)
                print(
                    f"{summary['controller']:<10} | "
                    f"{summary['delay_ms']:>8.1f} | "
                    f"{summary['success_rate']:>12.2f} | "
                    f"{summary['mean_survival_time']:>18.1f}"
                )

    print("\nSummary:")
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['controller']:<10} | "
            f"{s['delay_ms']:>8.1f} | "
            f"{s['success_rate']:>12.2f} | "
            f"{s['mean_survival_time']:>18.1f}"
        )

    if args.save_plot:
        plot_path = Path("results") / "survival_vs_delay.png"
        save_plot(summaries, plot_path)

    print(f"\nOutput JSONL: {os.path.normpath(str(output_path))}")


if __name__ == "__main__":
    main()
