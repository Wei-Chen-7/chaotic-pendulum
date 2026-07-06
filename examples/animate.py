"""Animate a double pendulum and its traced path to figures/double_pendulum.gif.

Run with ``python examples/animate.py``.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from _common import figure_path, use_dark_style

from pendulum import DoublePendulum, integrate


def main():
    use_dark_style()

    p = DoublePendulum(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    state0 = np.array([2.4, 2.0, 0.0, 0.0])  # a lively chaotic start

    dt = 0.005
    duration = 20.0
    t, traj = integrate(p.derivative, state0, dt=dt, n_steps=int(duration / dt))

    # Downsample to ~30 fps for a compact GIF.
    fps = 30
    stride = max(1, int(round(1.0 / (fps * dt))))
    traj = traj[::stride]

    (x1, y1), (x2, y2) = p.positions(traj.T)

    reach = p.L1 + p.L2 + 0.1
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Double pendulum")

    (trail,) = ax.plot([], [], "-", lw=1.2, color="#f6a623", alpha=0.7)
    (rods,) = ax.plot([], [], "-", lw=2.5, color="#dfe3e8")
    (bobs,) = ax.plot([], [], "o", ms=9, color="#4aa3ff")
    trail_len = 120

    def init():
        trail.set_data([], [])
        rods.set_data([], [])
        bobs.set_data([], [])
        return trail, rods, bobs

    def update(i):
        lo = max(0, i - trail_len)
        trail.set_data(x2[lo : i + 1], y2[lo : i + 1])
        rods.set_data([0.0, x1[i], x2[i]], [0.0, y1[i], y2[i]])
        bobs.set_data([x1[i], x2[i]], [y1[i], y2[i]])
        return trail, rods, bobs

    anim = FuncAnimation(
        fig, update, frames=len(traj), init_func=init, blit=True, interval=1000 / fps
    )

    out = figure_path("double_pendulum.gif")
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
