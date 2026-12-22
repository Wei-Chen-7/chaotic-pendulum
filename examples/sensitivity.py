"""Sensitive dependence on initial conditions -> figures/sensitivity.png.

An ensemble of pendulums is released from angles that differ by at most
a milliradian.  They move as one for a while, then fan apart; the spread grows
exponentially, at the rate set by the largest Lyapunov exponent.

Run with ``python examples/sensitivity.py``.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from _common import figure_path, use_dark_style

from pendulum import DoublePendulum, integrate, largest_lyapunov


def main():
    use_dark_style()

    p = DoublePendulum()
    n = 25
    spread = 1e-3  # radians: microscopically different starts
    offsets = np.linspace(0.0, spread, n)

    base = np.array([2.4, 2.0, 0.0, 0.0])
    states0 = np.tile(base[:, None], (1, n))
    states0[1] += offsets  # perturb theta2 only

    dt = 0.005
    duration = 25.0
    t, traj = integrate(p.derivative, states0, dt=dt, n_steps=int(duration / dt))
    # traj shape: (steps, 4, n)
    theta2 = traj[:, 1, :]

    # Ensemble spread about the mean (a proxy for trajectory separation).
    spread_t = np.std(theta2, axis=1)

    lam = largest_lyapunov(p, base, dt=0.005, t_total=40.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 2]})

    colors = plt.cm.turbo(np.linspace(0.05, 0.95, n))
    for k in range(n):
        ax1.plot(t, np.unwrap(theta2[:, k]), color=colors[k], lw=0.8, alpha=0.9)
    ax1.set_ylabel(r"lower angle $\theta_2$ (rad)")
    ax1.set_title(
        f"{n} pendulums, initial angles within {spread:g} rad of each other"
    )
    ax1.margins(x=0)

    ax2.semilogy(t, spread_t + 1e-12, color="#4aa3ff", lw=1.6, label="ensemble spread")
    # Reference exponential with the measured Lyapunov slope.
    mask = (t > 2) & (t < 12)
    ref0 = spread_t[np.argmax(t > 2)]
    ax2.semilogy(
        t[mask],
        ref0 * np.exp(lam * (t[mask] - t[mask][0])),
        "--",
        color="#f6a623",
        lw=1.4,
        label=rf"$e^{{\lambda t}}$, $\lambda \approx {lam:.2f}\,\mathrm{{s}}^{{-1}}$",
    )
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("spread (rad)")
    ax2.legend(loc="lower right", framealpha=0.2)
    ax2.margins(x=0)

    fig.tight_layout()
    out = figure_path("sensitivity.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
