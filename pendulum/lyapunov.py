"""Estimating the largest Lyapunov exponent.

The hallmark of deterministic chaos is *sensitive dependence on initial
conditions*: two trajectories that start an infinitesimal distance ``d0`` apart
separate on average like ``d(t) ~ d0 * exp(lambda * t)``.  The rate ``lambda``
is the largest Lyapunov exponent; ``lambda > 0`` is the quantitative signature
of chaos.

We use Benettin's algorithm.  A reference and a shadow trajectory are advanced
together; every ``renorm_every`` steps the separation is measured, its
logarithmic growth is accumulated, and the shadow is pulled back to distance
``d0`` from the reference along the current separation direction.  The
renormalisation keeps the pair infinitesimally close so the measured growth
reflects the local linearised dynamics rather than the finite size of the
attractor.
"""

from __future__ import annotations

import numpy as np

from .integrators import rk4_step


def largest_lyapunov(
    pendulum,
    state0,
    dt=0.005,
    t_total=40.0,
    d0=1e-8,
    renorm_every=100,
):
    """Estimate the largest Lyapunov exponent (per unit time).

    Parameters
    ----------
    pendulum:
        A :class:`~pendulum.model.DoublePendulum`.
    state0:
        Initial state ``[theta1, theta2, omega1, omega2]``.
    dt:
        Integration time step.
    t_total:
        Total integration time.  Longer runs give a less noisy estimate.
    d0:
        Size of the (small) separation held between the two trajectories.
    renorm_every:
        Number of steps between renormalisations.

    Returns
    -------
    float
        The estimated largest Lyapunov exponent in units of ``1 / time``.
    """
    f = pendulum.derivative
    n_steps = int(round(t_total / dt))

    ref = np.asarray(state0, dtype=float).copy()

    # Perturb along a fixed unit direction, scaled to magnitude d0.
    direction = np.array([0.0, 1.0, 0.0, 0.0])
    direction = direction / np.linalg.norm(direction)
    shadow = ref + d0 * direction

    log_sum = 0.0
    n_renorm = 0
    for step in range(1, n_steps + 1):
        ref = rk4_step(f, ref, dt)
        shadow = rk4_step(f, shadow, dt)

        if step % renorm_every == 0:
            diff = shadow - ref
            dist = np.linalg.norm(diff)
            log_sum += np.log(dist / d0)
            shadow = ref + (d0 / dist) * diff  # renormalise
            n_renorm += 1

    elapsed = n_renorm * renorm_every * dt
    return log_sum / elapsed
