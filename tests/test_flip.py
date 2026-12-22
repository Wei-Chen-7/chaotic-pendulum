"""The time-to-flip diagnostic must respect energy and be structured."""

import numpy as np

from pendulum import DoublePendulum, flip_map, integrate, time_to_flip


def test_low_energy_never_flips():
    """Released from small angles there is not enough energy to go over the top."""
    p = DoublePendulum()
    t = time_to_flip(p, 0.2, 0.2, dt=0.01, t_max=40.0)
    assert np.isnan(t)


def test_high_energy_flips_quickly():
    """Released near inverted, a rod goes over the top almost immediately."""
    p = DoublePendulum()
    t = time_to_flip(p, 3.0, 3.0, dt=0.01, t_max=40.0)
    assert np.isfinite(t)
    assert 0.0 < t < 5.0


def test_flip_map_has_stable_and_flipping_regions():
    """A coarse map contains both never-flip and fast-flip initial conditions."""
    p = DoublePendulum()
    _, _, times = flip_map(
        p,
        theta1_range=(-np.pi, np.pi),
        theta2_range=(-np.pi, np.pi),
        resolution=12,
        dt=0.02,
        t_max=20.0,
    )
    finite = np.isfinite(times)
    assert finite.any()          # some initial conditions flip
    assert (~finite).any()       # some never flip within t_max
    # The central low-energy region should not flip.
    mid = times.shape[0] // 2
    assert np.isnan(times[mid, mid])


def test_flip_map_symmetry():
    """The map is symmetric under (theta1, theta2) -> (-theta1, -theta2)."""
    p = DoublePendulum()
    _, _, times = flip_map(
        p,
        resolution=11,
        dt=0.02,
        t_max=15.0,
    )
    flipped = times[::-1, ::-1]
    both_num = np.isfinite(times) & np.isfinite(flipped)
    # Where both are finite they should match closely; nan pattern should mirror.
    assert np.allclose(times[both_num], flipped[both_num], atol=0.05)
    assert np.array_equal(np.isnan(times), np.isnan(flipped))


def test_grid_matches_fixed_batch_history():
    """Dropping flipped pendulums from the batch leaves the others untouched."""
    p = DoublePendulum()
    dt, n_steps = 0.02, 500
    axis1, axis2, times = flip_map(p, resolution=9, dt=dt, t_max=dt * n_steps)
    th1, th2 = np.meshgrid(axis1, axis2)
    state0 = np.stack([th1, th2, np.zeros_like(th1), np.zeros_like(th1)])
    _, traj = integrate(p.derivative, state0, dt=dt, n_steps=n_steps)

    over = (np.abs(traj[1:, :2]) > np.pi).any(axis=1)
    expected = np.where(over.any(axis=0), (over.argmax(axis=0) + 1) * dt, np.nan)
    assert np.array_equal(times, expected, equal_nan=True)
