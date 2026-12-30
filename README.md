# Embodied Eval Harness — Robotic Controller Robustness

**Research question:**
Which controllers survive robotic faults best — and what breaks first:
delay, jitter, backlash, or noise?

## Setup
- **Simulation:** MuJoCo CartPole (inlined MJCF, no external files or downloads).
- **Controllers:** PD stiff (`kp=50, kd=5, kp_theta=100, kd_theta=10`) vs PD compliant (`kp=20, kd=3, kp_theta=60, kd_theta=6`).
- **Faults:** Observation delay + optional jitter (ring buffer). Later: backlash, noise.

## Run
```bash
pip install -r requirements.txt
python src/run_eval.py
```

Fast sanity check:
```bash
python src/run_eval.py --smoke
```

## Status
v0.1 MVP — cartpole + PD + delay. In progress.
### Finding 1: Delay cliff for PD stabilizer

Controller: `PD_STIFF` (kp=1.0, kd=2.0, kp_theta=100.0, kd_theta=20.0).
Task: cartpole stabilization, dt=10 ms, max_steps=500, 20 episodes per delay.

| delay (ms) | success_rate | mean_survival_time |
| ---: | ---: | ---: |
| 0–60 | 1.00 | 500.0 |
| 80 | 1.00 | 350.4 |
| 100 | 0.05 | 189.6 |
| 120 | 0.00 | 51.2 |
| 140–200 | 0.00 | 49–58 |

**Critical delay** d* ≈ 90 ms (interpolated between 80 ms: 1.00 and 100 ms: 0.05).
Beyond 120 ms, the pole collapses within ~50 steps (0.5 s).

**Mechanism:** at dt=10 ms, 100 ms delay = 10 steps. Cartpole is unstable (pole angle
grows exponentially), so delayed feedback becomes positive feedback: the controller
pushes based on a state that no longer exists, amplifying the deviation. At 100 ms the
pole cannot be recovered regardless of gain within the tested range.



### Finding 2: Softer gains do not shift the delay cliff

Controllers:
- `PD_STIFF`:    kp=1.0, kd=2.0, kp_theta=100.0, kd_theta=20.0
- `PD_COMPLIANT`: kp=0.5, kd=1.0, kp_theta=80.0,  kd_theta=16.0

| delay (ms) | stiff success | stiff survival | compliant success | compliant survival |
| ---: | ---: | ---: | ---: | ---: |
| 0–60 | 1.00 | 500.0 | 1.00 | 500.0 |
| 80 | 1.00 | 350.4 | 1.00 | 425.2 |
| 100 | 0.05 | 189.6 | 0.05 | 159.1 |
| 120 | 0.00 | 51.2 | 0.00 | 70.6 |
| 140–200 | 0.00 | 49–58 | 0.00 | 56–62 |

**Both controllers share the same critical delay** d* ≈ 90 ms. Softer gains (0.5–0.8×)
do not shift the cliff; they only extend survival at the boundary (80 ms: 425 vs 350
steps, +21%) while success_rate stays identical.

**Interpretation:** delay robustness is governed by the feedback structure (latency in
the loop), not by PD gain. At 100 ms the delayed feedback is positive feedback regardless
of stiffness; lower gains slow escalation but do not prevent it.

**Hypothesis for v0.2:** predictive control (Kalman filter / Smith predictor) or
impedance control (low kp_theta, high kd_theta) may shift d* rightward, because they
change the feedback structure rather than just the gain.

## Honest Limitations
Toy scale, single scene, no RL baseline yet. No Kalman filter, backlash, noise, or arm2dof in v0.1.
