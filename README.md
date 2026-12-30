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

## Honest Limitations
Toy scale, single scene, no RL baseline yet. No Kalman filter, backlash, noise, or arm2dof in v0.1.
