"""Sensitive dependence on initial conditions: a positive Lyapunov exponent."""

import numpy as np

from pendulum import DoublePendulum, largest_lyapunov


def test_chaotic_regime_has_positive_exponent():
    """A high-energy start gives a clearly positive largest Lyapunov exponent."""
    p = DoublePendulum()
    lam = largest_lyapunov(
        p,
        state0=[np.pi / 2, np.pi / 2, 0.0, 0.0],
        dt=0.005,
        t_total=40.0,
    )
    # The classic chaotic double pendulum has lambda of order 1 per second.
    assert lam > 0.3


def test_small_oscillation_is_not_chaotic():
    """Small-amplitude motion is quasiperiodic: the exponent is near zero."""
    p = DoublePendulum()
    lam = largest_lyapunov(
        p,
        state0=[0.05, 0.02, 0.0, 0.0],
        dt=0.005,
        t_total=40.0,
    )
    # No exponential separation for a regular orbit.
    assert abs(lam) < 0.1


def test_chaotic_exceeds_regular():
    """The chaotic exponent is well above the regular one."""
    p = DoublePendulum()
    lam_chaos = largest_lyapunov(p, [np.pi / 2, np.pi / 2, 0.0, 0.0], t_total=40.0)
    lam_regular = largest_lyapunov(p, [0.05, 0.02, 0.0, 0.0], t_total=40.0)
    assert lam_chaos > lam_regular + 0.3
