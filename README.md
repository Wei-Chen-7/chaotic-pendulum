# chaotic-pendulum

A small double-pendulum simulator, written to be *checked* rather than just
watched. The dynamics come straight from the Lagrangian, the integrator is a
plain fourth-order Runge–Kutta, and the interesting physics — energy
conservation, the small-angle period, and exponential sensitivity to initial
conditions — is asserted in the test suite, not just asserted in prose.

The double pendulum is the cleanest textbook example of *deterministic chaos*:
the equations are exact and have no randomness in them, yet two pendulums
started a millionth of a radian apart end up doing completely different things
within a few seconds.

![Time-to-flip map](figures/flip_map.png)

Every pixel above is a starting configuration `(θ₁, θ₂)`, released from rest;
the colour is how long the pendulum takes to first flip over the top. The cool
central island never flips — it simply doesn't have the energy — and the
boundary around it is fractal. That fractal edge is chaos made visible: near it,
an arbitrarily small change in the initial angle changes the outcome.

## The model

Two point masses `m₁, m₂` hang from massless rigid rods of length `L₁, L₂`.
The angles `θ₁, θ₂` are measured from the downward vertical, so `θ = 0` hangs
straight down and `|θ| = π` is inverted. Writing the kinetic and potential
energy,

```
T = ½ m₁ L₁² θ₁'²
  + ½ m₂ ( L₁² θ₁'² + L₂² θ₂'² + 2 L₁ L₂ θ₁' θ₂' cos(θ₁ − θ₂) )

V = −(m₁ + m₂) g L₁ cos θ₁ − m₂ g L₂ cos θ₂,
```

the two Euler–Lagrange equations are *linear* in the angular accelerations
`θ₁''`, `θ₂''`. Rather than expanding the closed-form solution (which is long
and easy to typo), the code assembles the 2×2 system `A·[θ₁'', θ₂'']ᵀ = b` and
solves it directly in [`pendulum/model.py`](pendulum/model.py). Its determinant
is `L₁ L₂ (m₁ + m₂ − m₂ cos²(θ₁−θ₂))`, bounded below by `m₁ L₁ L₂ > 0`, so the
system is never singular.

The state vector is `[θ₁, θ₂, ω₁, ω₂]`, and every routine works on either a
single state of shape `(4,)` or a whole batch `(4, …)`, so a grid of a quarter
million pendulums integrates through the exact same code path as one.

## Integration

A fixed-step classical RK4 scheme ([`pendulum/integrators.py`](pendulum/integrators.py)).
RK4 is not symplectic, so it does not conserve energy exactly, but at a small
step its energy drift is tiny and — importantly — *bounded* over the runs here
rather than growing secularly. On a chaotic trajectory the relative energy drift
stays below `10⁻⁶` over ten seconds at `dt = 2 ms`.

## What the tests actually check

The suite ([`tests/`](tests/)) tests physics, not merely that the code runs:

| Claim | Test |
| --- | --- |
| Hanging and inverted states are equilibria; gravity is restoring | `test_model.py` |
| Batched dynamics agree with the scalar version | `test_model.py` |
| RK4 converges at fourth order (error ∝ `dt⁴`) | `test_integrator.py` |
| Total energy is conserved along a chaotic orbit | `test_integrator.py` |
| The `m₂ → 0`, small-angle limit recovers `T = 2π√(L/g)` | `test_period.py` |
| Period scales as `√L` | `test_period.py` |
| The largest Lyapunov exponent is positive in the chaotic regime | `test_lyapunov.py` |
| ...and ≈ 0 for small-amplitude (regular) motion | `test_lyapunov.py` |
| The flip map has both stable and flipping regions, and is symmetric | `test_flip.py` |
| A weakly driven damped pendulum settles to a period-1 orbit | `test_driven.py` |

```
pytest
```

The Lyapunov and flip-map tests are kept deliberately small so the suite stays
fast (a few seconds) and runs on every push via GitHub Actions.

## Sensitive dependence, quantified

The signature of chaos is that nearby trajectories separate exponentially,
`d(t) ~ d₀ e^{λt}`, with a positive largest Lyapunov exponent `λ`. We estimate
`λ` with Benettin's algorithm ([`pendulum/lyapunov.py`](pendulum/lyapunov.py)):
advance a reference and a shadow trajectory together, and every so often measure
their separation, accumulate its log-growth, and pull the shadow back to a tiny
fixed distance so the measurement always reflects the *local* stretching rate.

![Sensitivity](figures/sensitivity.png)

Twenty-five pendulums released within a milliradian of each other track together
for about five seconds, then fan out. The lower panel shows the ensemble spread
growing like `e^{λt}` at exactly the measured Lyapunov rate until it saturates
at the size of the system.

![Double pendulum animation](figures/double_pendulum.gif)

## Stretch: two more views of the phase space

A **Poincaré section** takes a snapshot of the state (`θ₂`, `ω₂`) every time the
upper rod swings up through `θ₁ = 0`, at fixed total energy. Regular orbits show
up as smooth closed curves; chaotic ones scatter points over an area — and both
coexist on a single energy surface.

![Poincaré section](figures/poincare.png)

A driven, damped single pendulum ([`pendulum/driven.py`](pendulum/driven.py))
reaches chaos by a different road. Sweeping the drive amplitude and sampling the
angular velocity once per drive period, a single steady state splits into two,
then four, then a chaotic band — the **period-doubling cascade**.

![Bifurcation diagram](figures/bifurcation.png)

## Layout

```
pendulum/        the package
  model.py         DoublePendulum: dynamics, energy, geometry
  integrators.py   rk4_step, integrate
  lyapunov.py      largest Lyapunov exponent (Benettin)
  flip.py          time-to-flip and the flip map
  analysis.py      period measurement and Poincaré sections
  driven.py        driven damped pendulum + bifurcation diagram
tests/           physics tests (pytest)
examples/        scripts that write the figures below
figures/         generated figures
```

## Getting started

```bash
pip install -e .          # or: pip install -r requirements.txt
pytest                    # run the physics tests

python examples/flip_map.py       # the showcase (figures/flip_map.png)
python examples/sensitivity.py    # exponential divergence
python examples/animate.py        # figures/double_pendulum.gif
python examples/poincare.py       # Poincaré section
python examples/bifurcation.py    # period-doubling cascade
```

`flip_map.py` takes optional `resolution` and `t_max` arguments; the committed
image is 500×500 with a 40-second horizon.

Requires only NumPy and Matplotlib.

## License

MIT — see [LICENSE](LICENSE).
