"""A driven, damped single pendulum -- a second route to chaos.

The equation of motion is

.. math::
    \\ddot\\theta + b\\,\\dot\\theta + \\frac{g}{L}\\sin\\theta
        = A\\cos(\\omega_D t) .

To keep the system autonomous (so the same RK4 integrator applies) we carry the
drive phase ``phi`` as a state variable with ``d(phi)/dt = omega_D``.  The state
is ``[theta, omega, phi]``.  Sweeping the drive amplitude ``A`` and sampling
the angular velocity once per drive period (a stroboscopic map) reveals the
classic period-doubling cascade into chaos.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .integrators import rk4_step


@dataclass(frozen=True)
class DrivenPendulum:
    """Driven, damped single pendulum.

    Parameters
    ----------
    b:
        Linear damping coefficient.
    A:
        Drive amplitude.
    omega_d:
        Drive angular frequency.
    g, L:
        Gravity and rod length (``g / L`` is the natural frequency squared).
    """

    b: float = 0.5
    A: float = 1.15
    omega_d: float = 2.0 / 3.0
    g: float = 1.0
    L: float = 1.0

    def derivative(self, state):
        """Return ``d(state)/dt`` for ``state = [theta, omega, phi]``."""
        state = np.asarray(state, dtype=float)
        theta, omega, phi = state[0], state[1], state[2]
        domega = -self.b * omega - (self.g / self.L) * np.sin(theta) + self.A * np.cos(phi)
        return np.array([omega, domega, np.full_like(np.asarray(phi, float), self.omega_d)])


def stroboscopic_samples(
    pendulum,
    state0=(0.2, 0.0),
    steps_per_period=400,
    n_transient=200,
    n_sample=200,
):
    """Sample the angular velocity once per drive period, after a transient.

    Returns ``omega`` (``d(theta)/dt``) sampled in phase with the drive at
    successive periods -- one column of a bifurcation diagram.  We record the
    angular velocity rather than the angle because it does not wrap around at
    ``+/- pi``, so running (over-the-top) solutions still plot cleanly.  On a
    period-1 attractor every sample is identical; period doubling makes them
    alternate between two values, and so on.
    """
    state = np.array([state0[0], state0[1], 0.0], dtype=float)
    return _strobe(pendulum, state, steps_per_period, n_transient, n_sample)


def _strobe(pendulum, state, steps_per_period, n_transient, n_sample):
    """Stroboscopic ``omega`` samples for one state ``(3,)`` or a batch ``(3, n)``.

    Returns an array of shape ``(n_sample,) + state.shape[1:]``.
    """
    period = 2.0 * np.pi / pendulum.omega_d
    dt = period / steps_per_period
    f = pendulum.derivative

    for _ in range(n_transient * steps_per_period):
        state = rk4_step(f, state, dt)

    samples = np.empty((n_sample,) + state.shape[1:])
    for i in range(n_sample):
        for _ in range(steps_per_period):
            state = rk4_step(f, state, dt)
        samples[i] = state[1]  # angular velocity omega
    return samples


def bifurcation_diagram(
    amplitudes,
    b=0.5,
    omega_d=2.0 / 3.0,
    g=1.0,
    L=1.0,
    steps_per_period=200,
    n_transient=100,
    n_sample=80,
):
    """Build a bifurcation diagram over a sweep of drive amplitudes.

    Returns
    -------
    a_out, omega_out:
        Flat arrays pairing each sampled angular velocity with its drive
        amplitude, ready to scatter-plot (``omega_out`` versus ``a_out``).
    """
    amplitudes = np.array(list(amplitudes))

    # Every amplitude shares the same time step, so the whole sweep advances as
    # one batch: ``A`` broadcasts against the trailing axis of the state.
    pend = DrivenPendulum(b=b, A=amplitudes, omega_d=omega_d, g=g, L=L)
    state = np.zeros((3, amplitudes.size))
    state[0] = 0.2  # same start as the stroboscopic_samples default
    samples = _strobe(pend, state, steps_per_period, n_transient, n_sample)
    return np.repeat(amplitudes, n_sample), samples.T.ravel()
