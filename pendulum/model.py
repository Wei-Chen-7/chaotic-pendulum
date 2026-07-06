"""The double-pendulum model: geometry, dynamics and energy.

The system is two point masses ``m1`` and ``m2`` hanging from massless rigid
rods of length ``L1`` and ``L2``.  ``theta1`` and ``theta2`` are the angles of
the upper and lower rods measured from the downward vertical, so
``theta = 0`` is the pendulum hanging straight down and ``|theta| = pi`` is the
inverted (over-the-top) configuration.

The state vector is ``[theta1, theta2, omega1, omega2]`` where ``omega_i`` is
the angular velocity ``d(theta_i)/dt``.  Every method accepts either a single
state of shape ``(4,)`` or a batch of states of shape ``(4, ...)`` -- the
component index is always the *first* axis -- which lets callers integrate a
whole grid of pendulums at once with the same code path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DoublePendulum:
    """A planar double pendulum in a uniform gravitational field.

    Parameters
    ----------
    m1, m2:
        Masses of the upper and lower bobs.
    L1, L2:
        Lengths of the upper and lower rods.
    g:
        Gravitational acceleration.
    """

    m1: float = 1.0
    m2: float = 1.0
    L1: float = 1.0
    L2: float = 1.0
    g: float = 9.81

    def derivative(self, state):
        r"""Return ``d(state)/dt`` for the equations of motion.

        The equations come from the Lagrangian

        .. math::
            \mathcal{L} = T - V

        with kinetic and potential energy

        .. math::
            T = \tfrac12 m_1 L_1^2\dot\theta_1^2
              + \tfrac12 m_2\big(L_1^2\dot\theta_1^2 + L_2^2\dot\theta_2^2
              + 2 L_1 L_2\dot\theta_1\dot\theta_2\cos(\theta_1-\theta_2)\big)

        .. math::
            V = -(m_1+m_2) g L_1\cos\theta_1 - m_2 g L_2\cos\theta_2 .

        The two Euler--Lagrange equations are linear in the angular
        accelerations, so we assemble the 2x2 system ``A [a1, a2]^T = b`` and
        solve it directly.  The determinant is
        ``L1 L2 (m1 + m2 - m2 cos^2 d)`` which is bounded below by
        ``m1 L1 L2 > 0``, so the system is never singular.
        """
        state = np.asarray(state, dtype=float)
        th1, th2, w1, w2 = state[0], state[1], state[2], state[3]
        m1, m2, L1, L2, g = self.m1, self.m2, self.L1, self.L2, self.g

        d = th1 - th2
        cos_d = np.cos(d)
        sin_d = np.sin(d)

        # A [a1, a2]^T = b, from the two Euler-Lagrange equations.
        a11 = (m1 + m2) * L1
        a12 = m2 * L2 * cos_d
        a21 = L1 * cos_d
        a22 = L2
        b1 = -m2 * L2 * w2**2 * sin_d - (m1 + m2) * g * np.sin(th1)
        b2 = L1 * w1**2 * sin_d - g * np.sin(th2)

        det = a11 * a22 - a12 * a21
        a1 = (b1 * a22 - a12 * b2) / det
        a2 = (a11 * b2 - b1 * a21) / det

        return np.array([w1, w2, a1, a2])

    def energy(self, state):
        """Return the total mechanical energy ``T + V`` of the state(s)."""
        state = np.asarray(state, dtype=float)
        th1, th2, w1, w2 = state[0], state[1], state[2], state[3]
        m1, m2, L1, L2, g = self.m1, self.m2, self.L1, self.L2, self.g

        cos_d = np.cos(th1 - th2)
        kinetic = 0.5 * m1 * L1**2 * w1**2 + 0.5 * m2 * (
            L1**2 * w1**2 + L2**2 * w2**2 + 2 * L1 * L2 * w1 * w2 * cos_d
        )
        potential = -(m1 + m2) * g * L1 * np.cos(th1) - m2 * g * L2 * np.cos(th2)
        return kinetic + potential

    def positions(self, state):
        """Return the Cartesian positions ``((x1, y1), (x2, y2))`` of the bobs.

        The origin is the fixed pivot and ``y`` points up, so a bob hanging
        straight down sits at negative ``y``.
        """
        state = np.asarray(state, dtype=float)
        th1, th2 = state[0], state[1]

        x1 = self.L1 * np.sin(th1)
        y1 = -self.L1 * np.cos(th1)
        x2 = x1 + self.L2 * np.sin(th2)
        y2 = y1 - self.L2 * np.cos(th2)
        return (x1, y1), (x2, y2)
