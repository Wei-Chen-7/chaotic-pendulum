"""Time integrators for autonomous systems ``d(state)/dt = f(state)``.

The double pendulum is autonomous (its right-hand side has no explicit time
dependence), so the integrators here take a plain callable ``f`` that maps a
state to its time derivative.  Everything is written with elementwise NumPy
operations, so the same routines integrate a single state of shape ``(4,)`` or
a whole batch of shape ``(4, ...)`` without change.
"""

from __future__ import annotations

import numpy as np


def rk4_step(f, state, dt):
    """Advance ``state`` by one classical fourth-order Runge--Kutta step.

    The global truncation error is ``O(dt^4)``; see
    :func:`tests.test_integrator` for the empirical convergence check.
    """
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate(f, state0, dt, n_steps):
    """Integrate ``f`` from ``state0`` for ``n_steps`` fixed RK4 steps.

    Parameters
    ----------
    f:
        Right-hand side ``f(state) -> d(state)/dt``.
    state0:
        Initial state, shape ``(4,)`` (or ``(4, ...)`` for a batch).
    dt:
        Time step.
    n_steps:
        Number of steps to take.

    Returns
    -------
    t:
        Array of sample times, shape ``(n_steps + 1,)``.
    traj:
        Trajectory of shape ``(n_steps + 1,) + state0.shape``, so
        ``traj[k]`` is the state at time ``t[k]``.
    """
    state = np.asarray(state0, dtype=float)
    traj = np.empty((n_steps + 1,) + state.shape, dtype=float)
    traj[0] = state
    for k in range(n_steps):
        state = rk4_step(f, state, dt)
        traj[k + 1] = state
    t = np.arange(n_steps + 1) * dt
    return t, traj
