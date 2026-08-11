# nilt-cfl-exponax

Reproduction scripts for:

> **CFL-Informed Parameter Selection for Exponential Time-Differencing Methods:
> From Numerical Feasibility to Thermodynamic Limits**
> Gorgi Pavlov, 2026.

Companion to *CFL-Informed Parameter Tuning for FFT-Based Numerical Inverse
Laplace Transforms* (Chemical Engineering Science).

## Dependency

The benchmarks import `exponax.cfl`, which implements the three-tier tuner and
is **not** part of upstream `exponax`. It lives on a branch of the fork:

```bash
pip install "exponax @ git+https://github.com/gogipav14/exponax.git@feature/cfl-informed-tuning"
```

Without it, every script here fails at import. The tiers are:

| Tier | Module | Constraint |
|---|---|---|
| 1 | `exponax.cfl.thermodynamic` | Physical floor: spectral content below `k_B T` is irreversibly lost |
| 2 | `exponax.cfl.dynamic_range` | Numerical floor: `exp(L_k dt)` must stay in floating-point range |
| 3 | `exponax.cfl.resolution` | `dt` resolves the dynamics, `dx` resolves the spectrum, plus dealiasing |

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install jax numpy matplotlib scipy
pip install "exponax @ git+https://github.com/gogipav14/exponax.git@feature/cfl-informed-tuning"
```

## Reproduce

```bash
python reproduce_paper.py          # regenerates all figures
```

Individual studies:

```bash
python benchmarks/nonlinear_cfl.py        # nonlinear CFL ablation
python benchmarks/pareto_front.py         # accuracy/cost Pareto fronts
python benchmarks/thermodynamic_limit.py  # thermodynamic floor
python benchmarks/linear_comparison.py    # linear NILT vs ETDRK
python benchmarks/nl_nilt_comparison.py   # nonlinear chromatography, NL-NILT vs ETDRK
python benchmarks/generate_figures.py     # figures only, from existing results
```

## Layout

- `benchmarks/` — the numerical studies behind the paper's figures
- `problems/` — problem definitions: diffusion, Burgers, Kuramoto-Sivashinsky,
  KdV, reaction-diffusion, chromatography
- `paper/` — manuscript sources
- `figures/` — generated output
- `reproduce_paper.py` — master script

## License

The scripts here follow the license of the manuscript repository. `exponax` and
the `exponax.cfl` extension are MIT.
