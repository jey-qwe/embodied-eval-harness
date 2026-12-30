"""Fault injection primitives — observation delay with optional jitter (v0.1 MVP)."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


class DelayFault:
    """Observation delay fault implemented as a fixed-size ring buffer."""

    def __init__(
        self,
        delay_ms: float = 0.0,
        jitter_ms: float = 0.0,
        dt: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.delay_ms = float(delay_ms)
        self.jitter_ms = float(jitter_ms)
        self.dt = float(dt)
        self.seed = int(seed)
        self._rng = np.random.RandomState(self.seed)

        max_steps = math.ceil((self.delay_ms + self.jitter_ms) / (self.dt * 1000.0)) + 2
        self._buffer: deque[np.ndarray] = deque(maxlen=max(1, max_steps))

    def apply(self, obs: np.ndarray) -> np.ndarray:
        if self.delay_ms == 0.0 and self.jitter_ms == 0.0:
            return obs

        self._buffer.append(np.array(obs, copy=True))
        if self.jitter_ms > 0.0:
            jitter = float(self._rng.uniform(-self.jitter_ms, self.jitter_ms))
        else:
            jitter = 0.0

        effective_delay_ms = max(0.0, self.delay_ms + jitter)
        delay_steps = int(round(effective_delay_ms / (self.dt * 1000.0)))
        idx = len(self._buffer) - 1 - delay_steps
        if idx < 0:
            return self._buffer[0]
        return self._buffer[idx]

    def reset(self) -> None:
        self._buffer.clear()


if __name__ == "__main__":
    f = DelayFault(delay_ms=100, dt=0.01)
    for i in range(20):
        out = f.apply(np.array([i, i, i, i]))
    print("delay smoke OK, last=", out)
