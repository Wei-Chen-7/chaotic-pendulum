"""The small-angle limit must recover the textbook pendulum period."""

import numpy as np

from pendulum import DoublePendulum, integrate, measure_period


def test_single_pendulum_small_angle_period():
    """With a negligible lower bob and small angles, ``theta1`` oscillates with
    the simple-pendulum period ``T = 2*pi*sqrt(L1/g)``.

    Sending ``m2 -> 0`` decouples the upper rod, which then behaves as a simple
    pendulum of length ``L1``.  At small amplitude the period is amplitude
    independent and equal to the textbook value.
    """
    L1, g = 1.0, 9.81
    p = DoublePendulum(m1=1.0, m2=1e-6, L1=L1, L2=1.0, g=g)

    dt = 0.001
    n = int(round(20.0 / dt))
    t, traj = integrate(p.derivative, [0.02, 0.0, 0.0, 0.0], dt=dt, n_steps=n)

    period = measure_period(t, traj[:, 0])
    expected = 2.0 * np.pi * np.sqrt(L1 / g)
    assert abs(period - expected) / expected < 1e-3


def test_period_scales_with_sqrt_length():
    """Doubling the rod length lengthens the period by ``sqrt(2)``."""
    g = 9.81

    def period_for(L1):
        p = DoublePendulum(m1=1.0, m2=1e-6, L1=L1, L2=1.0, g=g)
        dt = 0.001
        n = int(round(25.0 / dt))
        t, traj = integrate(p.derivative, [0.02, 0.0, 0.0, 0.0], dt=dt, n_steps=n)
        return measure_period(t, traj[:, 0])

    ratio = period_for(2.0) / period_for(1.0)
    assert abs(ratio - np.sqrt(2.0)) < 1e-2
