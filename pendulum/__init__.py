"""A small, well-tested double-pendulum simulator.

The public surface is deliberately narrow:

- :class:`~pendulum.model.DoublePendulum` -- dynamics, energy and geometry.
- :func:`~pendulum.integrators.rk4_step`, :func:`~pendulum.integrators.integrate`
  -- fourth-order Runge--Kutta integration.
- :func:`~pendulum.lyapunov.largest_lyapunov` -- largest Lyapunov exponent.
- :func:`~pendulum.flip.time_to_flip`, :func:`~pendulum.flip.flip_map`
  -- time-to-flip diagnostics.
- :func:`~pendulum.analysis.measure_period`,
  :func:`~pendulum.analysis.poincare_section` -- oscillation and phase-space
  diagnostics.
- :class:`~pendulum.driven.DrivenPendulum` and friends -- a driven damped
  pendulum for bifurcation studies.
"""

from __future__ import annotations

from .analysis import measure_period, poincare_section
from .driven import DrivenPendulum, bifurcation_diagram, stroboscopic_samples
from .flip import flip_map, time_to_flip
from .integrators import integrate, rk4_step
from .lyapunov import largest_lyapunov
from .model import DoublePendulum

__all__ = [
    "DoublePendulum",
    "rk4_step",
    "integrate",
    "largest_lyapunov",
    "time_to_flip",
    "flip_map",
    "measure_period",
    "poincare_section",
    "DrivenPendulum",
    "stroboscopic_samples",
    "bifurcation_diagram",
]

__version__ = "0.1.0"
