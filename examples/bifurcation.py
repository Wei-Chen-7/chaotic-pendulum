"""Period-doubling route to chaos in a driven damped pendulum.

Sweeping the drive amplitude and sampling the angular velocity once per drive
period (a stroboscopic map) shows a single value (period-1 motion) splitting into two,
then four, then a chaotic band -- the classic period-doubling cascade.

Run with ``python examples/bifurcation.py``.
Saves figures/bifurcation.png.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from _common import figure_path, use_dark_style

from pendulum import bifurcation_diagram


def main():
    use_dark_style()

    amplitudes = np.linspace(0.9, 1.5, 500)
    a, omega = bifurcation_diagram(
        amplitudes,
        b=0.5,
        omega_d=2.0 / 3.0,
        g=1.0,
        L=1.0,
        steps_per_period=200,
        n_transient=250,
        n_sample=70,
    )

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.plot(a, omega, ".", ms=0.6, color="#7dd3fc", alpha=0.5)
    ax.set_xlabel("drive amplitude $A$")
    ax.set_ylabel(r"$\omega$ sampled once per drive period (rad/s)")
    ax.set_title("Driven damped pendulum: period-doubling into chaos")
    ax.set_xlim(amplitudes[0], amplitudes[-1])
    fig.tight_layout()

    out = figure_path("bifurcation.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
