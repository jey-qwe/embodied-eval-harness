"""MuJoCo CartPole environment with inlined MJCF (v0.1 MVP)."""

from __future__ import annotations

import mujoco
import numpy as np

CARTPOLE_XML = """
<mujoco model="cartpole">
  <option timestep="0.01" integrator="RK4" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="rail" type="capsule" fromto="-3 0 0 3 0 0" size="0.02"
          rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>
    <body name="cart" pos="0 0 0">
      <joint name="slider" type="slide" axis="1 0 0" limited="true" range="-3 3" damping="0.1"/>
      <geom name="cart_geom" type="box" size="0.2 0.1 0.1" mass="1.0"
            rgba="0.2 0.4 0.8 1" contype="0" conaffinity="0"/>
      <body name="pole" pos="0 0 0">
        <!-- axis 0 -1 0: theta > 0 leans toward -x, so negative force pushes cart under pole -->
        <joint name="hinge" type="hinge" axis="0 -1 0" damping="0.01"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.6" size="0.03" mass="0.2"
              rgba="0.8 0.3 0.2 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide_motor" joint="slider" gear="1" ctrllimited="true" ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"""


class CartPoleEnv:
    """Minimal MuJoCo CartPole environment for controller robustness evaluation."""

    def __init__(self, dt: float = 0.01, max_steps: int = 500) -> None:
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.model = mujoco.MjModel.from_xml_string(CARTPOLE_XML)
        self.model.opt.timestep = self.dt
        self.data = mujoco.MjData(self.model)
        self._steps = 0
        self._rng = np.random.RandomState(0)

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.data.qpos[0],  # cart_x
                self.data.qvel[0],  # cart_x_dot
                self.data.qpos[1],  # pole_theta
                self.data.qvel[1],  # pole_theta_dot
            ],
            dtype=np.float64,
        )

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self._rng.uniform(-0.05, 0.05)
        self.data.qvel[0] = self._rng.uniform(-0.02, 0.02)
        self.data.qpos[1] = self._rng.uniform(-0.05, 0.05)
        self.data.qvel[1] = self._rng.uniform(-0.02, 0.02)
        self._steps = 0
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def step(self, force: float) -> tuple[np.ndarray, bool, dict]:
        clipped_force = float(np.clip(force, -20.0, 20.0))
        self.data.ctrl[0] = clipped_force
        mujoco.mj_step(self.model, self.data)
        self._steps += 1

        obs = self._get_obs()
        x = float(obs[0])
        theta = float(obs[2])
        done = bool(abs(theta) > 0.5 or abs(x) > 2.5 or self._steps >= self.max_steps)
        info = {"steps": self._steps, "theta": theta, "x": x}
        return obs, done, info

    def close(self) -> None:
        pass


if __name__ == "__main__":
    env = CartPoleEnv()
    obs = env.reset()
    for i in range(100):
        obs, done, info = env.step(0.0)
    print("smoke test OK, obs=", obs)
    env.close()
