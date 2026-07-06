"""Checks on the RK4 integrator: convergence order and energy behaviour."""

import numpy as np

from pendulum import DoublePendulum, integrate, rk4_step


def test_rk4_is_fourth_order():
    """Halving the step should cut the global error by roughly 2**4 = 16.

    We integrate a simple harmonic oscillator ``x'' = -x`` (state ``[x, v]``),
    whose exact solution is known, and measure the error at ``t = 1`` for two
    step sizes.
    """

    def f(state):
        x, v = state
        return np.array([v, -x])

    def error_at(dt):
        n = int(round(1.0 / dt))
        state = np.array([1.0, 0.0])
        for _ in range(n):
            state = rk4_step(f, state, dt)
        return abs(state[0] - np.cos(1.0))

    e_coarse = error_at(0.1)
    e_fine = error_at(0.05)
    order = np.log2(e_coarse / e_fine)
    assert 3.7 < order < 4.3


def test_energy_conserved_chaotic():
    """Energy drifts negligibly along a chaotic trajectory with small dt."""
    p = DoublePendulum()
    state0 = np.array([2.0, 1.0, 0.0, 0.0])  # high enough to be chaotic
    e0 = p.energy(state0)

    _, traj = integrate(p.derivative, state0, dt=0.002, n_steps=5000)  # 10 s
    energies = p.energy(traj.T)
    rel_drift = np.max(np.abs(energies - e0)) / abs(e0)
    assert rel_drift < 1e-4


def test_smaller_step_conserves_energy_better():
    """A finer step conserves energy better -- RK4 error scales with dt."""
    p = DoublePendulum()
    state0 = np.array([2.5, 1.5, 0.0, 0.0])
    e0 = p.energy(state0)

    def max_drift(dt):
        n = int(round(6.0 / dt))
        _, traj = integrate(p.derivative, state0, dt=dt, n_steps=n)
        return np.max(np.abs(p.energy(traj.T) - e0)) / abs(e0)

    assert max_drift(0.002) < max_drift(0.01)
