"""
Benchmark: NL-NILT vs ETDRK for nonlinear chromatography.

The key comparison of the paper: both NL-NILT (Laplace-domain iteration)
and ETDRK (time-domain stepping) can solve nonlinear chromatography PDEs.
This benchmark compares them head-to-head on the same physical problems.

NL-NILT approach:
    - Iterative re-linearization around operating point
    - Anderson acceleration (Type-I DIIS) on the solution vector
    - Each iteration = one CFL-tuned FFT-NILT evaluation
    - CFL framework: Algorithm 1 (a, T, N tuning)

ETDRK approach:
    - Exponential time differencing for linear part (exact in spectral space)
    - Runge-Kutta substeps for nonlinear binding term
    - Each step = one spectral update
    - CFL framework: Algorithm 2 (dt, N tuning)

Both share the same thermodynamic floor: spectral components below k_B*T
are irreversibly lost, regardless of which method is used.
"""

from __future__ import annotations

import sys
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# Path setup
sys.path.insert(0, os.path.expanduser("~/nilt-cfl"))
sys.path.insert(0, os.path.expanduser("~/nilt-cfl-exponax"))
sys.path.insert(0, os.path.expanduser("~/exponax"))
sys.path.insert(0, os.path.expanduser("~/github_repos/nl-nilt-paper"))

from problems.chromatography import (
    ChromatographyProblem,
    get_chromatography_problems,
    HAS_NL_NILT,
)


@dataclass
class NLNiltBenchmarkResult:
    """Result of NL-NILT solve for one problem."""
    problem_name: str
    method: str = "NL-NILT"

    # Solution
    t: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None

    # Performance
    wall_time_us: float = 0.0
    n_iterations: int = 0
    converged: bool = False

    # CFL parameters used
    N_fft: int = 0
    a_bromwich: float = 0.0
    T_period: float = 0.0

    # Quality
    final_residual: float = 0.0
    strategy: str = ""


@dataclass
class ETDRKBenchmarkResult:
    """Result of ETDRK solve for one problem."""
    problem_name: str
    method: str = "ETDRK"

    # Solution
    t: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None

    # Performance
    wall_time_us: float = 0.0
    n_steps: int = 0
    dt: float = 0.0

    # CFL parameters used
    N_spatial: int = 0
    dt_cfl: float = 0.0
    feasible: bool = False

    # Quality
    dt_halving_error: float = 0.0


@dataclass
class ComparisonResult:
    """Head-to-head result for one chromatography problem."""
    problem_name: str
    nonlinearity: str

    nl_nilt: Optional[NLNiltBenchmarkResult] = None
    etdrk: Optional[ETDRKBenchmarkResult] = None

    # Cross-validation (if both methods ran)
    rmse_difference: float = float('inf')
    max_difference: float = float('inf')

    # Thermodynamic analysis
    k_max_thermal: float = float('inf')
    fraction_recoverable: float = 1.0


# ---------------------------------------------------------------------------
# NL-NILT solver wrapper
# ---------------------------------------------------------------------------

def solve_nl_nilt(
    problem: ChromatographyProblem,
    n_eval_points: int = 200,
) -> NLNiltBenchmarkResult:
    """Solve chromatography problem via NL-NILT."""
    if not HAS_NL_NILT:
        print("  NL-NILT not available, skipping.")
        return NLNiltBenchmarkResult(problem_name=problem.name)

    from cadet_lab.nilt.nonlinear import nl_nilt_solve

    binding = problem.make_binding_model()

    print(f"  NL-NILT: solving {problem.name} (binding={problem.binding_type})...")
    t_start = time.perf_counter()

    result = nl_nilt_solve(
        binding=binding,
        t_end=problem.t_end,
        c_feed=problem.c_feed,
        max_iterations=15,
        eps_conv=1e-4,
        strategy="auto",
        anderson_depth=5,
    )

    wall_time = time.perf_counter() - t_start

    bench = NLNiltBenchmarkResult(
        problem_name=problem.name,
        t=result.t,
        c=result.c,
        wall_time_us=wall_time * 1e6,
        n_iterations=result.n_iterations,
        converged=result.converged,
        N_fft=result.metadata.get("N_linear", 0),
        strategy=result.metadata.get("strategy", ""),
        final_residual=result.metadata.get("final_residual_norm", 0.0),
    )

    if result.tuned_params is not None:
        bench.a_bromwich = result.tuned_params.a
        bench.T_period = result.tuned_params.T

    print(f"    converged={result.converged}, "
          f"iterations={result.n_iterations}, "
          f"strategy={bench.strategy}")
    print(f"    wall_time={wall_time*1000:.1f} ms, "
          f"N_fft={bench.N_fft}")

    return bench


# ---------------------------------------------------------------------------
# ETDRK solver wrapper
# ---------------------------------------------------------------------------

def solve_etdrk(
    problem: ChromatographyProblem,
    n_eval_points: int = 200,
) -> ETDRKBenchmarkResult:
    """Solve chromatography problem via ETDRK (spectral time stepping).

    For the linear transport + linear binding case, this is exact.
    For nonlinear binding, this uses the linearized approximation
    (same as ETDRK order 0 — linear-only integration).

    A proper nonlinear ETDRK would require a custom stepper with
    the binding residual as the nonlinear term. This benchmark uses
    the linearized version as the ETDRK baseline, which is analogous
    to the first NL-NILT iteration (linear solve).
    """
    from exponax.cfl import tune_etdrk_params

    Pe = problem.peclet
    tau = problem.residence_time
    L_domain = problem.domain_extent_factor
    N = problem.N_spatial

    # Dimensionless parameters
    diffusivity = 1.0 / Pe
    velocity_dimless = 1.0
    T_end_dimless = problem.t_end / tau * 1.2  # 20% margin

    print(f"  ETDRK: solving {problem.name} (Pe={Pe:.0f}, tau={tau:.1f}s)...")

    # Linear operator function for the CFL tuner
    def linear_operator_fn(derivative_operator):
        from exponax._spectral import build_laplace_operator
        return (diffusivity * build_laplace_operator(derivative_operator)
                - velocity_dimless * derivative_operator[0])

    tuned = tune_etdrk_params(
        num_spatial_dims=1,
        domain_extent=L_domain,
        num_points=N,
        t_end=T_end_dimless,
        linear_operator_fn=linear_operator_fn,
    )

    dt_dimless = tuned.dt
    n_steps = max(int(np.ceil(T_end_dimless / dt_dimless)), 1)
    dt_actual = T_end_dimless / n_steps

    # Create stepper
    from exponax.stepper import AdvectionDiffusion
    stepper = AdvectionDiffusion(
        num_spatial_dims=1,
        domain_extent=L_domain,
        num_points=N,
        dt=dt_actual,
        velocity=velocity_dimless,
        diffusivity=diffusivity,
    )

    # Initial condition: zero everywhere
    x = jnp.linspace(0, L_domain, N, endpoint=False)
    u = jnp.zeros(N)[None, :]

    # Outlet index (X=1.0 in dimensionless coordinates)
    outlet_idx = int(N / L_domain * 1.0)
    inlet_width = int(0.1 * N / L_domain)

    # Time stepping with inlet injection
    t_eval = np.linspace(max(problem.t_end * 0.01, 0.1), problem.t_end, n_eval_points)
    T_eval_dimless = t_eval / tau
    C_out = np.zeros(n_eval_points)

    t_current = 0.0
    eval_idx = 0

    t_start = time.perf_counter()

    for step in range(n_steps):
        u = u.at[0, :inlet_width].set(1.0)
        u = stepper(u)
        t_current += dt_actual

        while eval_idx < n_eval_points and t_current >= T_eval_dimless[eval_idx]:
            C_out[eval_idx] = float(u[0, outlet_idx])
            eval_idx += 1

    wall_time = time.perf_counter() - t_start

    # Scale by feed concentration
    C_out *= problem.c_feed

    bench = ETDRKBenchmarkResult(
        problem_name=problem.name,
        t=t_eval,
        c=C_out,
        wall_time_us=wall_time * 1e6,
        n_steps=n_steps,
        dt=dt_actual * tau,  # Back to dimensional
        N_spatial=N,
        dt_cfl=tuned.dt * tau,
        feasible=tuned.feasible,
    )

    print(f"    n_steps={n_steps}, dt={bench.dt*1000:.2f} ms, "
          f"feasible={tuned.feasible}")
    print(f"    wall_time={wall_time*1000:.1f} ms")

    return bench


# ---------------------------------------------------------------------------
# Head-to-head comparison
# ---------------------------------------------------------------------------

def compare_single_problem(
    problem: ChromatographyProblem,
) -> ComparisonResult:
    """Run NL-NILT and ETDRK on the same chromatography problem."""
    print(f"\n{'='*60}")
    print(f"Problem: {problem.name}")
    print(f"  {problem.description}")
    print(f"  Ka={problem.henry_constant:.1f}, c_feed={problem.c_feed}, "
          f"nonlinearity={problem.nonlinearity}")
    print(f"{'='*60}")

    # Solve with both methods
    nl_result = solve_nl_nilt(problem)
    etdrk_result = solve_etdrk(problem)

    # Cross-validate on shared time points
    rmse = float('inf')
    max_diff = float('inf')

    if (nl_result.t is not None and len(nl_result.t) > 0 and
            etdrk_result.t is not None and len(etdrk_result.t) > 0):
        # Interpolate to common time grid
        t_common = etdrk_result.t
        c_nl = np.interp(t_common, nl_result.t, nl_result.c)
        c_etdrk = etdrk_result.c

        diff = c_nl - c_etdrk
        rmse = float(np.sqrt(np.mean(diff**2)))
        max_diff = float(np.max(np.abs(diff)))

        print(f"\n  Cross-validation:")
        print(f"    RMSE(NL-NILT vs ETDRK) = {rmse:.6f}")
        print(f"    Max |diff| = {max_diff:.6f}")

    return ComparisonResult(
        problem_name=problem.name,
        nonlinearity=problem.nonlinearity,
        nl_nilt=nl_result,
        etdrk=etdrk_result,
        rmse_difference=rmse,
        max_difference=max_diff,
    )


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(results: list[ComparisonResult]):
    """Print comparison summary table."""
    print(f"\n{'='*80}")
    print("NL-NILT vs ETDRK: Chromatography Benchmark Summary")
    print(f"{'='*80}")

    header = (
        f"{'Problem':<25s} "
        f"{'NL-NILT (ms)':<14s} "
        f"{'ETDRK (ms)':<12s} "
        f"{'Speedup':<10s} "
        f"{'RMSE':<12s} "
        f"{'NL-iters':<10s}"
    )
    print(header)
    print("-" * 80)

    for r in results:
        nl_time = r.nl_nilt.wall_time_us / 1000 if r.nl_nilt else float('nan')
        et_time = r.etdrk.wall_time_us / 1000 if r.etdrk else float('nan')

        if nl_time > 0 and et_time > 0:
            ratio = et_time / nl_time
            speedup = f"{ratio:.0f}x NILT"
        else:
            speedup = "N/A"

        n_iter = r.nl_nilt.n_iterations if r.nl_nilt else 0

        print(
            f"{r.problem_name:<25s} "
            f"{nl_time:<14.1f} "
            f"{et_time:<12.1f} "
            f"{speedup:<10s} "
            f"{r.rmse_difference:<12.6f} "
            f"{n_iter:<10d}"
        )

    print(f"\nNote: ETDRK uses linearized binding (order 0). "
          f"NL-NILT uses full nonlinear iteration.")
    print(f"For linear problems, both methods should agree closely.")
    print(f"For nonlinear problems, NL-NILT is expected to be more accurate.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_nl_nilt_benchmark(
    problems: Optional[list[str]] = None,
) -> list[ComparisonResult]:
    """Run the full NL-NILT vs ETDRK benchmark suite.

    Args:
        problems: Optional list of problem names to run.
            If None, runs all chromatography problems.

    Returns:
        List of ComparisonResult for each problem.
    """
    all_problems = get_chromatography_problems()

    if problems is not None:
        selected = {k: v for k, v in all_problems.items() if k in problems}
    else:
        selected = all_problems

    results = []
    for name, problem in selected.items():
        try:
            result = compare_single_problem(problem)
            results.append(result)
        except Exception as e:
            print(f"\n  ERROR on {name}: {e}")
            import traceback
            traceback.print_exc()

    print_summary(results)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="NL-NILT vs ETDRK chromatography benchmark"
    )
    parser.add_argument(
        "--problems", nargs="*", default=None,
        help="Problem names to run (default: all)"
    )
    args = parser.parse_args()

    results = run_nl_nilt_benchmark(problems=args.problems)
