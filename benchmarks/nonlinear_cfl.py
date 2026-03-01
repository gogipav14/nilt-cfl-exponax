"""
Benchmark: Nonlinear CFL-tuned vs manual dt.

For nonlinear PDEs, compares:
1. CFL-tuned dt (Algorithm 2) vs exponax defaults vs aggressive dt
2. For chromatography problems: NL-NILT (Laplace domain iteration) vs ETDRK

Key insight: NL-NILT iterates on the nonlinearity in Laplace space
(re-linearization + Anderson), while ETDRK evaluates nonlinearity
directly each time step. CFL constraints govern both approaches.
"""

from __future__ import annotations

import sys
import os
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import exponax as ex
from exponax._spectral import build_derivative_operator, build_laplace_operator
from exponax.cfl import tune_etdrk_params
from exponax.cfl.diagnostics import dt_halving_error


@dataclass
class NonlinearCFLResult:
    """Result of CFL vs manual dt comparison."""
    problem_name: str
    dt_cfl: float
    dt_default: float
    dt_aggressive: float
    rmse_cfl: float
    rmse_default: float
    rmse_aggressive: float
    time_cfl_us: float
    time_default_us: float
    time_aggressive_us: float
    E_dt_cfl: float       # dt-halving error with CFL dt
    E_dt_default: float   # dt-halving error with default dt
    E_dt_aggressive: float  # dt-halving error with aggressive dt


def _run_stepper(stepper_factory, u0, dt, t_end, n_timing=20):
    """Run a stepper and return (u_final, wall_time_us). Uses fori_loop for speed."""
    n_steps = max(int(np.ceil(t_end / dt)), 1)
    dt_actual = t_end / n_steps

    stepper = stepper_factory(dt_actual)

    @jax.jit
    def run(u):
        def body(i, u):
            return stepper(u)
        return jax.lax.fori_loop(0, n_steps, body, u)

    # Warmup
    u = run(u0)
    _ = jax.block_until_ready(u)

    # Timed runs
    times = []
    for _ in range(n_timing):
        t_start = time.perf_counter()
        u = run(u0)
        _ = jax.block_until_ready(u)
        times.append((time.perf_counter() - t_start) * 1e6)

    return u, float(np.median(times))


def _compute_dt_halving_error(stepper_factory, u0, dt, t_end):
    """Compute dt-halving convergence error. Uses fori_loop for speed."""
    n_steps_1 = max(int(np.ceil(t_end / dt)), 1)
    dt_1 = t_end / n_steps_1
    stepper_1 = stepper_factory(dt_1)

    @jax.jit
    def run1(u):
        return jax.lax.fori_loop(0, n_steps_1, lambda i, u: stepper_1(u), u)

    u = run1(u0)

    n_steps_2 = 2 * n_steps_1
    dt_2 = t_end / n_steps_2
    stepper_2 = stepper_factory(dt_2)

    @jax.jit
    def run2(u):
        return jax.lax.fori_loop(0, n_steps_2, lambda i, u: stepper_2(u), u)

    u_half = run2(u0)

    return dt_halving_error(u, u_half)


def benchmark_burgers(
    nu: float = 0.01,
    L: float = 2 * np.pi,
    N: int = 256,
    t_end: float = 1.0,
):
    """CFL-tuned vs manual dt for 1D Burgers equation."""
    print(f"\n{'='*60}")
    print(f"Burgers: nu={nu}, L={L:.2f}, N={N}, t_end={t_end}")
    print(f"{'='*60}")

    def stepper_factory(dt):
        return ex.stepper.Burgers(
            num_spatial_dims=1, domain_extent=L, num_points=N,
            dt=dt, diffusivity=nu, order=2,
        )

    x = jnp.linspace(0, L, N, endpoint=False)
    u0 = jnp.sin(x)[None, :]

    # CFL-tuned dt
    def lin_op_fn(deriv_op):
        return nu * build_laplace_operator(deriv_op)

    params = tune_etdrk_params(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        t_end=t_end, linear_operator_fn=lin_op_fn,
        nonlinear_type='quadratic', etdrk_order=2,
    )
    dt_cfl = params.dt

    # Default dt (common exponax choice)
    dt_default = 0.1

    # Aggressive dt (deliberately too large)
    dt_aggressive = 0.5

    print(f"  dt_CFL={dt_cfl:.4f}, dt_default={dt_default}, dt_aggressive={dt_aggressive}")

    # Run reference solution at very small dt
    u_ref, _ = _run_stepper(stepper_factory, u0, 0.001, t_end, n_timing=1)

    # Run each dt
    u_cfl, time_cfl = _run_stepper(stepper_factory, u0, dt_cfl, t_end)
    u_def, time_def = _run_stepper(stepper_factory, u0, dt_default, t_end)
    u_agg, time_agg = _run_stepper(stepper_factory, u0, dt_aggressive, t_end)

    ref = np.array(u_ref)
    rmse_cfl = float(np.sqrt(np.mean((np.array(u_cfl) - ref) ** 2)))
    rmse_def = float(np.sqrt(np.mean((np.array(u_def) - ref) ** 2)))
    rmse_agg = float(np.sqrt(np.mean((np.array(u_agg) - ref) ** 2)))

    # dt-halving errors
    E_cfl = _compute_dt_halving_error(stepper_factory, u0, dt_cfl, t_end)
    E_def = _compute_dt_halving_error(stepper_factory, u0, dt_default, t_end)
    E_agg = _compute_dt_halving_error(stepper_factory, u0, dt_aggressive, t_end)

    print(f"  CFL:        RMSE={rmse_cfl:.2e}, E_dt={E_cfl:.2e}, time={time_cfl:.1f} us")
    print(f"  Default:    RMSE={rmse_def:.2e}, E_dt={E_def:.2e}, time={time_def:.1f} us")
    print(f"  Aggressive: RMSE={rmse_agg:.2e}, E_dt={E_agg:.2e}, time={time_agg:.1f} us")

    return NonlinearCFLResult(
        problem_name="burgers_1d",
        dt_cfl=dt_cfl, dt_default=dt_default, dt_aggressive=dt_aggressive,
        rmse_cfl=rmse_cfl, rmse_default=rmse_def, rmse_aggressive=rmse_agg,
        time_cfl_us=time_cfl, time_default_us=time_def, time_aggressive_us=time_agg,
        E_dt_cfl=E_cfl, E_dt_default=E_def, E_dt_aggressive=E_agg,
    )


def benchmark_ks(
    L: float = 60.0,
    N: int = 128,
    t_end: float = 50.0,
):
    """CFL-tuned vs manual dt for Kuramoto-Sivashinsky."""
    print(f"\n{'='*60}")
    print(f"Kuramoto-Sivashinsky: L={L}, N={N}, t_end={t_end}")
    print(f"{'='*60}")

    def stepper_factory(dt):
        return ex.stepper.KuramotoSivashinskyConservative(
            num_spatial_dims=1, domain_extent=L, num_points=N,
            dt=dt, order=2,
        )

    x = jnp.linspace(0, L, N, endpoint=False)
    u0 = (jnp.sin(2 * np.pi * x / L) + 0.5 * jnp.sin(4 * np.pi * x / L))[None, :]

    # CFL-tuned dt
    def lin_op_fn(deriv_op):
        return (-1.0 * build_laplace_operator(deriv_op, order=2)
                - 1.0 * build_laplace_operator(deriv_op, order=4))

    params = tune_etdrk_params(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        t_end=t_end, linear_operator_fn=lin_op_fn,
        nonlinear_type='quadratic', etdrk_order=2,
    )
    dt_cfl = params.dt
    dt_default = 0.1
    dt_aggressive = 1.0

    print(f"  dt_CFL={dt_cfl:.4f}, dt_default={dt_default}, dt_aggressive={dt_aggressive}")

    # Reference at small dt
    u_ref, _ = _run_stepper(stepper_factory, u0, 0.01, t_end, n_timing=1)

    u_cfl, time_cfl = _run_stepper(stepper_factory, u0, dt_cfl, t_end)
    u_def, time_def = _run_stepper(stepper_factory, u0, dt_default, t_end)
    u_agg, time_agg = _run_stepper(stepper_factory, u0, dt_aggressive, t_end)

    ref = np.array(u_ref)
    rmse_cfl = float(np.sqrt(np.mean((np.array(u_cfl) - ref) ** 2)))
    rmse_def = float(np.sqrt(np.mean((np.array(u_def) - ref) ** 2)))
    rmse_agg = float(np.sqrt(np.mean((np.array(u_agg) - ref) ** 2)))

    E_cfl = _compute_dt_halving_error(stepper_factory, u0, dt_cfl, t_end)
    E_def = _compute_dt_halving_error(stepper_factory, u0, dt_default, t_end)
    E_agg = _compute_dt_halving_error(stepper_factory, u0, dt_aggressive, t_end)

    print(f"  CFL:        RMSE={rmse_cfl:.2e}, E_dt={E_cfl:.2e}, time={time_cfl:.1f} us")
    print(f"  Default:    RMSE={rmse_def:.2e}, E_dt={E_def:.2e}, time={time_def:.1f} us")
    print(f"  Aggressive: RMSE={rmse_agg:.2e}, E_dt={E_agg:.2e}, time={time_agg:.1f} us")

    return NonlinearCFLResult(
        problem_name="ks_1d",
        dt_cfl=dt_cfl, dt_default=dt_default, dt_aggressive=dt_aggressive,
        rmse_cfl=rmse_cfl, rmse_default=rmse_def, rmse_aggressive=rmse_agg,
        time_cfl_us=time_cfl, time_default_us=time_def, time_aggressive_us=time_agg,
        E_dt_cfl=E_cfl, E_dt_default=E_def, E_dt_aggressive=E_agg,
    )


def run_all_nonlinear_benchmarks():
    """Run all nonlinear CFL benchmarks."""
    results = []
    results.append(benchmark_burgers())
    results.append(benchmark_ks())

    print(f"\n{'='*90}")
    print("SUMMARY: CFL-Tuned vs Manual dt (Nonlinear Problems)")
    print(f"{'='*90}")
    print(f"{'Problem':<15} {'dt_CFL':>8} {'RMSE_CFL':>10} {'E_dt_CFL':>10} "
          f"{'dt_def':>8} {'RMSE_def':>10} {'E_dt_def':>10} "
          f"{'dt_agg':>8} {'RMSE_agg':>10}")
    print("-" * 90)
    for r in results:
        print(f"{r.problem_name:<15} {r.dt_cfl:>8.4f} {r.rmse_cfl:>10.2e} {r.E_dt_cfl:>10.2e} "
              f"{r.dt_default:>8.4f} {r.rmse_default:>10.2e} {r.E_dt_default:>10.2e} "
              f"{r.dt_aggressive:>8.4f} {r.rmse_aggressive:>10.2e}")


if __name__ == "__main__":
    run_all_nonlinear_benchmarks()
