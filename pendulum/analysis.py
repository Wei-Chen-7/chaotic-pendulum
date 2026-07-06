"""Diagnostics: oscillation periods and Poincare sections."""

from __future__ import annotations

import numpy as np


def measure_period(t, y, level=None):
    """Estimate the oscillation period of a signal from its up-crossings.

    The period is the mean spacing between successive times at which ``y``
    crosses ``level`` moving upward.  Crossing times are refined by linear
    interpolation between samples, so the estimate is not limited to the
    sampling resolution.

    Parameters
    ----------
    t:
        Sample times, strictly increasing.
    y:
        Signal sampled at ``t``.
    level:
        Crossing level.  Defaults to the midpoint ``(max + min) / 2``, which is
        robust for a clean oscillation.

    Returns
    -------
    float
        The mean period.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if level is None:
        level = 0.5 * (y.max() + y.min())

    s = y - level
    up = (s[:-1] <= 0.0) & (s[1:] > 0.0)
    idx = np.nonzero(up)[0]
    if idx.size < 2:
        raise ValueError("need at least two up-crossings to measure a period")

    # Linear interpolation for the sub-sample crossing time.
    frac = -s[idx] / (s[idx + 1] - s[idx])
    t_cross = t[idx] + frac * (t[idx + 1] - t[idx])
    return float(np.mean(np.diff(t_cross)))


def poincare_section(t, traj, plane_index=0, direction=1):
    """Sample a Poincare section where one angle crosses zero.

    Records the state each time component ``plane_index`` (``theta1`` by
    default) crosses zero in the given ``direction`` (``+1`` for upward), using
    linear interpolation to land on the section.  A common way to visualise a
    double pendulum's phase space is to plot the resulting ``(theta2, omega2)``
    points at fixed energy.

    Parameters
    ----------
    t:
        Sample times.
    traj:
        Trajectory of shape ``(n, 4)`` (as returned by
        :func:`pendulum.integrators.integrate`).
    plane_index:
        Component whose zero-crossing defines the section (0 = ``theta1``).
    direction:
        ``+1`` for upward crossings, ``-1`` for downward.

    Returns
    -------
    t_cross:
        Times of the section crossings.
    states:
        Array of shape ``(m, 4)`` with the interpolated states on the section.
    """
    t = np.asarray(t, dtype=float)
    traj = np.asarray(traj, dtype=float)
    s = traj[:, plane_index]

    if direction >= 0:
        cross = (s[:-1] <= 0.0) & (s[1:] > 0.0)
    else:
        cross = (s[:-1] >= 0.0) & (s[1:] < 0.0)
    idx = np.nonzero(cross)[0]

    if idx.size == 0:
        return np.empty(0), np.empty((0, traj.shape[1]))

    frac = -s[idx] / (s[idx + 1] - s[idx])
    t_cross = t[idx] + frac * (t[idx + 1] - t[idx])
    states = traj[idx] + frac[:, None] * (traj[idx + 1] - traj[idx])
    return t_cross, states
