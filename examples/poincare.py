"""A Poincare section of the double pendulum -> figures/poincare.png.

At a fixed total energy we record ``(theta2, omega2)`` every time the upper rod
swings up through ``theta1 = 0``.  Regular (quasiperiodic) orbits trace smooth
closed curves; chaotic orbits scatter points over a 2-D region.  A single
energy surface typically shows both -- islands of order in a chaotic sea.

Run with ``python examples/poincare.py``.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from _common import figure_path, use_dark_style

from pendulum import DoublePendulum, integrate, poincare_section


def omega1_for_energy(p, energy, theta2):
    """Solve for ``omega1`` on the section (theta1 = 0, omega2 = 0)."""
    # E = 0.5 (m1+m2) L1^2 w1^2 - (m1+m2) g L1 - m2 g L2 cos(theta2)
    v = (m := p.m1 + p.m2) * p.g * p.L1 + p.m2 * p.g * p.L2 * np.cos(theta2)
    disc = 2.0 * (energy + v) / (m * p.L1**2)
    return np.sqrt(disc) if disc > 0 else None


def main():
    use_dark_style()
    p = DoublePendulum()

    # Energy chosen (above the down state) to sit in the mixed regime.
    e_min = -(p.m1 + p.m2) * p.g * p.L1 - p.m2 * p.g * p.L2
    energy = e_min + 15.0

    dt = 0.004
    n_steps = int(2500.0 / dt)  # long run for a well-populated section

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, 12))

    for c, theta2 in zip(colors, np.linspace(-2.6, 2.6, 12)):
        w1 = omega1_for_energy(p, energy, theta2)
        if w1 is None:
            continue
        state0 = np.array([0.0, theta2, w1, 0.0])
        t, traj = integrate(p.derivative, state0, dt=dt, n_steps=n_steps)
        _, states = poincare_section(t, traj, plane_index=0, direction=1)
        if states.shape[0] == 0:
            continue
        th2 = (states[:, 1] + np.pi) % (2 * np.pi) - np.pi
        ax.plot(th2, states[:, 3], ".", ms=1.2, color=c, alpha=0.7)

    ax.set_xlabel(r"$\theta_2$ (rad)")
    ax.set_ylabel(r"$\omega_2$ (rad/s)")
    ax.set_title(rf"Poincare section at $\theta_1=0^\uparrow$, $E = {energy:.1f}$ J")
    ax.set_xlim(-np.pi, np.pi)
    fig.tight_layout()

    out = figure_path("poincare.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
