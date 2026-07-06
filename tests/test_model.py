"""Physics checks on the model itself: equilibria, energy and geometry."""

import numpy as np

from pendulum import DoublePendulum


def test_hanging_equilibrium_is_stationary():
    """At rest hanging straight down, all derivatives vanish."""
    p = DoublePendulum()
    deriv = p.derivative([0.0, 0.0, 0.0, 0.0])
    assert np.allclose(deriv, 0.0, atol=1e-12)


def test_inverted_equilibrium_is_stationary():
    """The fully inverted configuration is also an equilibrium (unstable)."""
    p = DoublePendulum()
    deriv = p.derivative([np.pi, np.pi, 0.0, 0.0])
    assert np.allclose(deriv, 0.0, atol=1e-12)


def test_gravity_is_restoring():
    """A single rod displaced from vertical (the other upright) swings back.

    With ``theta1 = theta2`` the rods are collinear and the coupling term
    ``sin(theta1 - theta2)`` vanishes, so we displace one rod at a time to probe
    the restoring torque on that rod cleanly.
    """
    p = DoublePendulum()
    # Upper rod displaced, lower upright: upper accelerates back (negative).
    _, _, a1, _ = p.derivative([0.3, 0.0, 0.0, 0.0])
    assert a1 < 0.0
    # Lower rod displaced, upper upright: lower accelerates back (negative).
    _, _, _, a2 = p.derivative([0.0, 0.3, 0.0, 0.0])
    assert a2 < 0.0


def test_potential_energy_minimum_at_bottom():
    """Hanging straight down is the global minimum of potential energy."""
    p = DoublePendulum()
    e_bottom = p.energy([0.0, 0.0, 0.0, 0.0])
    for th1, th2 in [(0.5, 0.0), (0.0, 0.5), (np.pi, 0.0), (1.0, -1.0)]:
        assert p.energy([th1, th2, 0.0, 0.0]) > e_bottom


def test_positions_geometry():
    """Bob positions match the rod lengths and angles."""
    p = DoublePendulum(L1=1.0, L2=2.0)
    (x1, y1), (x2, y2) = p.positions([0.0, 0.0, 0.0, 0.0])
    assert np.isclose(x1, 0.0) and np.isclose(y1, -1.0)
    assert np.isclose(x2, 0.0) and np.isclose(y2, -3.0)

    # Upper rod horizontal (theta1 = pi/2), lower rod hanging down.
    (x1, y1), (x2, y2) = p.positions([np.pi / 2, 0.0, 0.0, 0.0])
    assert np.isclose(x1, 1.0) and np.isclose(y1, 0.0)
    assert np.isclose(x2, 1.0) and np.isclose(y2, -2.0)


def test_derivative_vectorised_matches_scalar():
    """Batched evaluation agrees with looping over states one at a time."""
    rng = np.random.default_rng(0)
    p = DoublePendulum(m1=1.3, m2=0.7, L1=0.9, L2=1.4)
    states = rng.uniform(-2.0, 2.0, size=(4, 6))
    batched = p.derivative(states)
    for j in range(states.shape[1]):
        assert np.allclose(batched[:, j], p.derivative(states[:, j]))
