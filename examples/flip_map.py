"""The showcase: a time-to-flip map over initial angles -> figures/flip_map.png.

Each pixel is an initial condition ``(theta1, theta2)``, released from rest.
The colour is how long until the double pendulum first flips over the top;
dark pixels never flip within the time limit.  The boundary between "flips" and
"never flips" is fractal -- a direct fingerprint of the chaotic dynamics.

Run with ``python examples/flip_map.py [resolution] [t_max]``.
Higher resolution is sharper but slower; the whole grid is integrated at once.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from matplotlib import pyplot as plt

from _common import figure_path, use_dark_style

from pendulum import DoublePendulum, flip_map


def main():
    resolution = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    t_max = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0

    use_dark_style()
    p = DoublePendulum()

    print(f"computing {resolution}x{resolution} flip map (t_max={t_max}s)...")
    start = time.time()
    th1_axis, th2_axis, times = flip_map(
        p,
        theta1_range=(-np.pi, np.pi),
        theta2_range=(-np.pi, np.pi),
        resolution=resolution,
        dt=0.01,
        t_max=t_max,
    )
    print(f"done in {time.time() - start:.1f}s")
    frac = np.mean(np.isfinite(times))
    print(f"{frac:.1%} of initial conditions flipped within {t_max}s")

    cmap = plt.cm.magma.copy()
    cmap.set_bad("#0b1a2b")  # never-flip region, a cool tone distinct from magma

    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(
        times,
        origin="lower",
        extent=[-np.pi, np.pi, -np.pi, np.pi],
        cmap=cmap,
        aspect="equal",
    )
    ax.set_xlabel(r"initial upper angle $\theta_1$ (rad)")
    ax.set_ylabel(r"initial lower angle $\theta_2$ (rad)")
    ax.set_title("Time until the double pendulum first flips over")
    ticks = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("time to first flip (s)")

    fig.tight_layout()
    out = figure_path("flip_map.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
