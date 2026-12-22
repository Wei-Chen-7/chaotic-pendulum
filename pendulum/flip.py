"""Time-to-flip: how long until a pendulum first goes over the top.

Release the double pendulum from rest at initial angles ``(theta1, theta2)``
and wait until either rod first swings through the vertical, i.e. until
``|theta1|`` or ``|theta2|`` exceeds ``pi`` (we never wrap the angles, so a
raw value past ``pi`` means the rod has gone over the top).  For some starting
angles this happens quickly, for others the motion has too little energy to
ever flip.  Mapping this time over the ``(theta1, theta2)`` plane produces the
famous fractal-boundaried image.

The integration is fully vectorised: ``theta1`` and ``theta2`` may be arrays of
any (broadcastable) shape and the whole grid is advanced simultaneously.
"""

from __future__ import annotations

import numpy as np

from .integrators import rk4_step


def time_to_flip(pendulum, theta1, theta2, dt=0.01, t_max=100.0, flip_angle=np.pi):
    """Return the time until first flip, released from rest.

    Parameters
    ----------
    pendulum:
        A :class:`~pendulum.model.DoublePendulum`.
    theta1, theta2:
        Initial angles.  May be scalars or (broadcastable) arrays; the return
        value has the broadcast shape.
    dt:
        Integration time step.
    t_max:
        Maximum time to integrate before giving up on a flip.
    flip_angle:
        Angle (from vertical) counted as "flipped".

    Returns
    -------
    numpy.ndarray
        Time of first flip for each initial condition, or ``nan`` where no
        flip occurred within ``t_max``.
    """
    theta1 = np.asarray(theta1, dtype=float)
    theta2 = np.asarray(theta2, dtype=float)
    shape = np.broadcast_shapes(theta1.shape, theta2.shape)

    th1 = np.broadcast_to(theta1, shape).astype(float).copy()
    th2 = np.broadcast_to(theta2, shape).astype(float).copy()
    state = np.stack([th1, th2, np.zeros(shape), np.zeros(shape)])

    flip_time = np.full(shape, np.nan)
    f = pendulum.derivative
    n_steps = int(round(t_max / dt))

    if shape == ():
        # A single pendulum: step the plain (4,) state until it flips.
        for step in range(1, n_steps + 1):
            state = rk4_step(f, state, dt)
            if abs(state[0]) > flip_angle or abs(state[1]) > flip_angle:
                flip_time[()] = step * dt
                break
        return flip_time

    # Pendulums evolve independently, so drop each one from the batch once it
    # has flipped; ``active`` maps the remaining columns back to the grid.
    state = state.reshape(4, -1)
    flat_time = flip_time.reshape(-1)  # a view: writes land in flip_time
    active = np.arange(flat_time.size)
    for step in range(1, n_steps + 1):
        if active.size == 0:
            break
        state = rk4_step(f, state, dt)
        flipped = (np.abs(state[0]) > flip_angle) | (np.abs(state[1]) > flip_angle)
        if flipped.any():
            flat_time[active[flipped]] = step * dt
            active = active[~flipped]
            state = np.compress(~flipped, state, axis=1)

    return flip_time


def flip_map(
    pendulum,
    theta1_range=(-np.pi, np.pi),
    theta2_range=(-np.pi, np.pi),
    resolution=200,
    dt=0.01,
    t_max=100.0,
):
    """Compute a time-to-flip map over a grid of initial angles.

    Returns
    -------
    theta1_axis, theta2_axis:
        The 1-D coordinate axes of the grid.
    times:
        Array of shape ``(resolution, resolution)`` with ``times[i, j]`` the
        flip time for ``theta1 = theta1_axis[j]``, ``theta2 = theta2_axis[i]``
        (row index is ``theta2``), suitable for :func:`matplotlib.pyplot.imshow`.
    """
    theta1_axis = np.linspace(theta1_range[0], theta1_range[1], resolution)
    theta2_axis = np.linspace(theta2_range[0], theta2_range[1], resolution)
    th1_grid, th2_grid = np.meshgrid(theta1_axis, theta2_axis)
    times = time_to_flip(pendulum, th1_grid, th2_grid, dt=dt, t_max=t_max)
    return theta1_axis, theta2_axis, times
