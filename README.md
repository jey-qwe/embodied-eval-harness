# Embodied Eval Harness

A minimal evaluation harness for robotic controllers under fault injection.

**TL;DR:** On cartpole stabilization at dt=10 ms, a PD controller survives
delays up to ~70 ms (success_rate 1.00 at 60 ms, 0.05 at 80 ms). Softer PD
gains (0.5–0.8×) do not shift the cliff; they only extend survival at the
boundary (80 ms: 4× higher success, +21% survival). Mechanism: at 80 ms =
8 steps delay, the delayed feedback becomes positive feedback regardless of
gain. Next: test whether predictive control (Smith predictor / Kalman filter)
— which changes the feedback structure, not just the gain — shifts the cliff
rightward.

---

## Research question

> Which controllers survive robotic faults best — and what breaks first:
> delay, jitter, backlash, or noise?

## What is built (v0.1)

- **`src/env_cartpole.py`** — MuJoCo CartPole environment (inlined MJCF, no external files)
  - State `[x, x_dot, theta, theta_dot]`, force clipped to `[-20, 20] N`
  - Done when `|theta| > 0.5 rad` or `|x| > 2.5 m` or `steps >= max_steps`
  - Reset starts near `theta ≈ 0, x ≈ 0` (±0.05 rad, ±0.05 m)
- **`src/controllers.py`** — PD controller with two presets:
  - `PD_STIFF`: `kp=1.0, kd=2.0, kp_theta=100.0, kd_theta=20.0` (ζ ≈ 1.0)
  - `PD_COMPLIANT`: `kp=0.5, kd=1.0, kp_theta=80.0, kd_theta=16.0` (softer gains, same ratio)
- **`src/faults.py`** — `DelayFault` (ring buffer, optional jitter)
- **`src/run_eval.py`** — sweep script: controller × delay → success_rate, survival_time
- **Metrics:** success_rate (`|theta|<0.5 and |x|<2.5` at episode end), mean_survival_time

## Results (v0.1)

Setup: dt=10 ms, max_steps=500, 20 episodes per condition, seed=42 + episode_idx.
Success criterion: `|theta| < 0.5 rad AND |x| < 2.5 m` at episode end.

### Finding 1: Delay cliff for PD stabilizer

Controller: `PD_STIFF` (kp=1.0, kd=2.0, kp_theta=100.0, kd_theta=20.0).

| delay (ms) | success_rate | mean_survival_time |
| ---: | ---: | ---: |
| 0–60 | 1.00 | 500.0 |
| 80 | 0.05 | 350.4 |
| 100 | 0.05 | 189.6 |
| 120 | 0.00 | 51.2 |
| 140–200 | 0.00 | 49–58 |

**Critical delay** d* ≈ 70 ms (between 60 ms: 1.00 and 80 ms: 0.05).
At 80 ms, 95% of episodes fail; at 100 ms, survival halves to ~190 steps;
at 120+ ms, the pole collapses within ~50 steps (0.5 s).

**Mechanism:** at dt=10 ms, 80 ms delay = 8 steps. Cartpole is unstable;
delayed feedback becomes positive feedback — the controller pushes based on
a state that no longer exists, amplifying the deviation.

### Finding 2: Softer gains give a small edge at the boundary, but do not shift the cliff

Controllers:
- `PD_STIFF`: `kp=1.0, kd=2.0, kp_theta=100.0, kd_theta=20.0`
- `PD_COMPLIANT`: `kp=0.5, kd=1.0, kp_theta=80.0, kd_theta=16.0`

| delay (ms) | stiff success | stiff survival | compliant success | compliant survival |
| ---: | ---: | ---: | ---: | ---: |
| 0–60 | 1.00 | 500.0 | 1.00 | 500.0 |
| 80 | 0.05 | 350.4 | **0.20** | **425.2** |
| 100 | 0.05 | 189.6 | 0.00 | 159.1 |
| 120+ | 0.00 | 51–58 | 0.00 | 56–62 |

**Cliffs:** stiff d* ≈ 70 ms, compliant d* ≈ 75 ms — difference within noise at n=20.
At the boundary (80 ms) compliant gives **4× higher success** (0.20 vs 0.05) and
**+21% survival** (425 vs 350).

**Interpretation:** softer gains (0.5–0.8×) do not shift the critical delay
fundamentally, but they extend survival at the boundary. Delay robustness is
governed by feedback latency (80 ms = 8 steps), not by PD gain.

### Preliminary: impedance (high damping) makes it worse

Grid-test (n=5 per condition, strict success criterion) with impedance
configurations (high `kd_theta/kp_theta` ratio ≈ 0.6):

| controller | kpt | kdt | ratio | success @ 0 ms | cliff |
| --- | ---: | ---: | ---: | ---: | ---: |
| stiff (baseline) | 100 | 20 | 0.20 | 1.00 | ~70 ms |
| impedance_120_70 | 120 | 70 | 0.58 | 1.00 | <60 ms |
| impedance_B (50/30) | 50 | 30 | 0.60 | 0.40 | <60 ms |

High damping does not help under delayed feedback — it makes things worse.
Mechanism: the derivative term uses delayed velocity; with high kd, delayed
velocity feedback becomes positive feedback and destabilizes the loop.

**Hypothesis for v0.2:** predictive control (Smith predictor / Kalman filter)
estimates the current state from delayed observations — it changes the
feedback structure, not just the gain. Test whether it shifts d* rightward.

## Honest limitations

- **Toy scale, single scene.** Cartpole only; no arm2dof, no 2D/3D reaching tasks.
- **One fault axis.** Delay only. Jitter is supported in `DelayFault` but not swept;
  backlash, noise, battery sag, watchdog freeze are not implemented.
- **2 PD controllers + impedance grid-test only.** No PPO / learned controller,
  no Kalman / Smith predictor yet.
- **n=20 per condition.** Small; boundary effects (e.g., 80 ms) may have ±0.1 noise.
- **No KV / cache modeling** (irrelevant here, but note for scale).
- **Success criterion is strict** (`|theta|<0.5 and |x|<2.5`). Earlier runs used
  `(not done) or |theta|<0.5` which over-counted cart-fall episodes; numbers in
  Finding 1–2 reflect the strict criterion.
- **Rust not implemented.** The plan originally mentioned a Rust fault-injection
  core; v0.1 is pure Python. Rust will be considered for sEMG firmware later.

## Related work / provenance

- **Cartpole / inverted pendulum** — classic benchmark in control theory (Åström & Furuta).
- **Impedance control** — Hogan (1985), "Impedance control: an approach to manipulation".
- **Feedback latency instability** — standard result in networked control systems
  (e.g., tips on delay margins).
- **Prosthesis control with sEMG** — next project (left half of the pipeline:
  biosignal → controller). This repo is the right half (controller → fault-injection
  evaluation).

## Reproduce

```bash
pip install -r requirements.txt

# Smoke test (1 episode each, delay 0 and 100)
python src/run_eval.py --smoke --controller stiff --delay_ms_list "0,100" --n_episodes 1

# Full sweep (stiff + compliant, 20 episodes per delay)
python src/run_eval.py --controller both \
  --delay_ms_list "0,20,40,60,80,100,120,140,160,180,200" \
  --n_episodes 20 \
  --output_jsonl results/baseline_v3.jsonl \
  --save_plot
  What's next (v0.2)
Smith predictor / Kalman filter — estimate current state from delayed
observations. Hypothesis: shifts cliff d* rightward (from ~70 ms to ~120+ ms)
because it changes the feedback structure, not just the gain.

kdt sweep — fixed kpt=100, kd_theta ∈ {10, 20, 30, 40, 50}. Confirm that
increasing damping monotonically shrinks the cliff (mechanism proof).

Backlash fault — second fault axis (state machine with dead zone + hysteresis).

sEMG — next project: biosignal → controller (left half of the pipeline).

License
MIT

text


