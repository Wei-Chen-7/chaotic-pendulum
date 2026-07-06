"""The driven damped pendulum: transient decay and phase-space sampling."""

import numpy as np

from pendulum import DoublePendulum, DrivenPendulum, integrate, poincare_section
from pendulum.driven import stroboscopic_samples


def test_weak_drive_settles_to_period_one():
    """A weakly driven, damped pendulum settles onto a single periodic orbit.

    After the transient, sampling once per drive period should return the same
    angular velocity every time (a period-1 attractor), so the spread of
    samples is tiny.
    """
    pend = DrivenPendulum(b=0.5, A=0.5, omega_d=2.0 / 3.0, g=1.0, L=1.0)
    samples = stroboscopic_samples(
        pend,
        steps_per_period=400,
        n_transient=200,
        n_sample=40,
    )
    assert np.ptp(samples) < 1e-3


def test_undriven_damped_pendulum_decays_to_rest():
    """With no drive, damping brings the pendulum to the hanging equilibrium."""
    pend = DrivenPendulum(b=0.5, A=0.0, omega_d=1.0, g=1.0, L=1.0)
    samples = stroboscopic_samples(
        pend,
        state0=(1.0, 0.0),
        steps_per_period=200,
        n_transient=300,
        n_sample=20,
    )
    assert np.allclose(samples, 0.0, atol=1e-3)


def test_poincare_section_lands_on_the_plane():
    """Every recorded Poincare point has theta1 == 0 (on the section)."""
    p = DoublePendulum()
    t, traj = integrate(p.derivative, [2.0, 1.0, 0.0, 0.0], dt=0.005, n_steps=4000)
    t_cross, states = poincare_section(t, traj, plane_index=0, direction=1)
    assert states.shape[0] > 3
    assert np.allclose(states[:, 0], 0.0, atol=1e-6)
