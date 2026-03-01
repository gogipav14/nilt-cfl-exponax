"""
Benchmark: Linear head-to-head — NILT-CFL vs ETDRK.

For linear PDEs (diffusion, advection-diffusion), both methods give exact
solutions modulo discretization. This benchmark compares:
    - Accuracy vs analytical solution
    - Runtime (wall clock)
    - Parameter sensitivity (how forgiving each method is)
    - Thermodynamic floor effects at long simulation times

These problems have Laplace-domain transfer functions (NILT) AND can be
time-stepped (ETDRK), enabling direct comparison.
"""

from __future__ import annotations

import sys
import os
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

# Enable double precision for fair comparison
jax.config.update("jax_enable_x64", True)

# Add NILT-CFL to path
sys.path.insert(0, os.path.expanduser("~/nilt-cfl"))
from nilt_fft import fft_nilt, eps_im
from tuner import tune_params, refine_until_accept
from problems import semi_infinite_diffusion, packed_bed

# Exponax imports
import exponax as ex
from exponax.cfl import tune_etdrk_params, thermodynamic_cutoff


@dataclass
class ComparisonResult:
    """Result of NILT vs ETDRK comparison on a single problem."""
    problem_name: str

    # NILT results
    nilt_rmse: float
    nilt_time_us: float
    nilt_N: int
    nilt_eps_im: float

    # ETDRK results
    etdrk_rmse: float
    etdrk_time_us: float
    etdrk_dt: float
    etdrk_n_steps: int
    etdrk_N_spatial: int

    # Thermodynamic analysis
    k_max_thermal: float
    fraction_recoverable: float


def benchmark_diffusion_1d(
    nu: float = 0.01,
    L: float = 2 * np.pi,
    N: int = 256,
    t_end: float = 10.0,
    n_timing_runs: int = 50,
) -> ComparisonResult:
    """Compare NILT vs ETDRK for 1D diffusion: u_t = nu u_xx.

    Analytical solution for sin(k*x) initial condition:
        u(x,t) = exp(-nu * k^2 * t) * sin(k*x)
    """
    print(f"\n{'='*60}")
    print(f"1D Diffusion: nu={nu}, L={L:.2f}, N={N}, t_end={t_end}")
    print(f"{'='*60}")

    # Analytical reference at t=t_end
    x = jnp.linspace(0, L, N, endpoint=False)
    u_exact = jnp.exp(-nu * t_end) * jnp.sin(x) + 0.5 * jnp.exp(-9 * nu * t_end) * jnp.sin(3 * x)

    # ---- ETDRK ----
    stepper = ex.stepper.Diffusion(
        num_spatial_dims=1,
        domain_extent=L,
        num_points=N,
        dt=0.1,  # Will be tuned
        diffusivity=nu,
    )

    # CFL-tuned dt
    def lin_op_fn(deriv_op):
        from exponax._spectral import build_laplace_operator
        return nu * build_laplace_operator(deriv_op)

    params = tune_etdrk_params(
        num_spatial_dims=1,
        domain_extent=L,
        num_points=N,
        t_end=t_end,
        linear_operator_fn=lin_op_fn,
        etdrk_order=0,
    )

    dt_etdrk = params.dt
    n_steps = max(int(np.ceil(t_end / dt_etdrk)), 1)
    dt_etdrk = t_end / n_steps

    stepper = ex.stepper.Diffusion(
        num_spatial_dims=1,
        domain_extent=L,
        num_points=N,
        dt=dt_etdrk,
        diffusivity=nu,
    )

    # Initial condition
    u0 = jnp.sin(x) + 0.5 * jnp.sin(3 * x)
    u0 = u0[None, :]  # Add channel axis

    # Warmup
    u = u0
    for _ in range(n_steps):
        u = stepper(u)
    _ = jax.block_until_ready(u)

    # Timed run
    etdrk_times = []
    for _ in range(n_timing_runs):
        u = u0
        t_start = time.perf_counter()
        for _ in range(n_steps):
            u = stepper(u)
        _ = jax.block_until_ready(u)
        etdrk_times.append((time.perf_counter() - t_start) * 1e6)

    u_etdrk = np.array(u[0])
    etdrk_rmse = float(np.sqrt(np.mean((u_etdrk - np.array(u_exact)) ** 2)))
    etdrk_time_us = float(np.median(etdrk_times))

    print(f"  ETDRK: dt={dt_etdrk:.4f}, n_steps={n_steps}, RMSE={etdrk_rmse:.2e}, "
          f"time={etdrk_time_us:.1f} us")

    # ---- NILT ----
    # For diffusion with sin(k*x) IC, each mode has a transfer function
    # F_k(s) = 1 / (s + nu*k^2), so f_k(t) = exp(-nu*k^2*t)
    # We can invert each mode separately

    # Use the packed-bed-like approach: create F(s) for the combined signal
    def F_diffusion(s):
        # Combined transfer function for the two-mode IC
        import cmath
        return 1.0 / (s + nu) + 0.5 / (s + 9 * nu)

    nilt_params = tune_params(t_end=t_end, alpha_c=-nu, C=1.5, kappa=2.0)

    nilt_result = refine_until_accept(
        F_diffusion, nilt_params, t_end=t_end,
        eps_im_max=1e-3, eps_conv=1e-3, N_max=65536,
        t_eval_min=0.1, n_timing_runs=n_timing_runs,
    )

    # NILT RMSE: compare f(t) against analytical f(t) = exp(-nu*t) + 0.5*exp(-9*nu*t)
    if len(nilt_result['f_eval']) > 0:
        t_nilt = nilt_result['t_eval']
        f_analytical = np.exp(-nu * t_nilt) + 0.5 * np.exp(-9 * nu * t_nilt)
        nilt_rmse = float(np.sqrt(np.mean((nilt_result['f_eval'] - f_analytical) ** 2)))
    else:
        nilt_rmse = float('inf')

    print(f"  NILT:  N={nilt_result['N']}, eps_im={nilt_result['eps_im']:.2e}, "
          f"RMSE={nilt_rmse:.2e}, time={nilt_result['timing_median_us']:.1f} us")

    # ---- Thermodynamic analysis ----
    deriv_op = ex._spectral.build_derivative_operator(1, L, N)
    L_op = lin_op_fn(deriv_op)
    thermo = thermodynamic_cutoff(L_op, dt_etdrk, n_steps)

    print(f"  Thermal: {thermo['fraction_recoverable']*100:.1f}% modes recoverable "
          f"(k_max_thermal={params.k_max_thermal:.1f})")

    return ComparisonResult(
        problem_name="diffusion_1d",
        nilt_rmse=nilt_rmse,
        nilt_time_us=nilt_result['timing_median_us'],
        nilt_N=nilt_result['N'],
        nilt_eps_im=nilt_result['eps_im'],
        etdrk_rmse=etdrk_rmse,
        etdrk_time_us=etdrk_time_us,
        etdrk_dt=dt_etdrk,
        etdrk_n_steps=n_steps,
        etdrk_N_spatial=N,
        k_max_thermal=params.k_max_thermal,
        fraction_recoverable=thermo['fraction_recoverable'],
    )


def benchmark_advection_diffusion_1d(
    nu: float = 0.01,
    c: float = 1.0,
    L: float = 2 * np.pi,
    N: int = 256,
    t_end: float = 5.0,
    n_timing_runs: int = 50,
) -> ComparisonResult:
    """Compare NILT vs ETDRK for 1D advection-diffusion: u_t + c u_x = nu u_xx.

    Analytical: u(x,t) = exp(-nu*k^2*t) * sin(k*(x - c*t))
    """
    print(f"\n{'='*60}")
    print(f"1D Advection-Diffusion: nu={nu}, c={c}, L={L:.2f}, N={N}, t_end={t_end}")
    print(f"{'='*60}")

    x = jnp.linspace(0, L, N, endpoint=False)
    u_exact = jnp.exp(-nu * t_end) * jnp.sin(x - c * t_end)

    # ---- ETDRK ----
    def lin_op_fn(deriv_op):
        from exponax._spectral import build_laplace_operator, build_gradient_inner_product_operator
        diffusion = nu * build_laplace_operator(deriv_op)
        advection = -build_gradient_inner_product_operator(
            deriv_op, jnp.array([c]), order=1
        )
        return advection + diffusion

    params = tune_etdrk_params(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        t_end=t_end, linear_operator_fn=lin_op_fn, etdrk_order=0,
    )

    dt_etdrk = params.dt
    n_steps = max(int(np.ceil(t_end / dt_etdrk)), 1)
    dt_etdrk = t_end / n_steps

    stepper = ex.stepper.AdvectionDiffusion(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        dt=dt_etdrk, velocity=c, diffusivity=nu,
    )

    u0 = jnp.sin(x)[None, :]

    # Warmup + timed run
    u = u0
    for _ in range(n_steps):
        u = stepper(u)
    _ = jax.block_until_ready(u)

    etdrk_times = []
    for _ in range(n_timing_runs):
        u = u0
        t_start = time.perf_counter()
        for _ in range(n_steps):
            u = stepper(u)
        _ = jax.block_until_ready(u)
        etdrk_times.append((time.perf_counter() - t_start) * 1e6)

    u_etdrk = np.array(u[0])
    etdrk_rmse = float(np.sqrt(np.mean((u_etdrk - np.array(u_exact)) ** 2)))
    etdrk_time_us = float(np.median(etdrk_times))

    print(f"  ETDRK: dt={dt_etdrk:.4f}, n_steps={n_steps}, RMSE={etdrk_rmse:.2e}, "
          f"time={etdrk_time_us:.1f} us")

    # ---- NILT ----
    # For mode k=1: f(t) = exp(-nu*t)*cos(c*t)
    # Laplace transform: F(s) = (s+nu) / ((s+nu)^2 + c^2)
    # Must use real-valued F(s) for NILT Hermitian spectrum construction
    def F_advdiff(s):
        return (s + nu) / ((s + nu)**2 + c**2)

    nilt_params = tune_params(t_end=t_end, alpha_c=-nu, C=1.0, kappa=2.0)
    nilt_result = refine_until_accept(
        F_advdiff, nilt_params, t_end=t_end,
        eps_im_max=1e-3, eps_conv=1e-3, N_max=65536,
        t_eval_min=0.1, n_timing_runs=n_timing_runs,
    )

    # NILT RMSE: f(t) = Re[exp(-(nu+i*c)*t)] = exp(-nu*t)*cos(c*t) for mode k=1
    if len(nilt_result['f_eval']) > 0:
        t_nilt = nilt_result['t_eval']
        f_analytical = np.exp(-nu * t_nilt) * np.cos(c * t_nilt)
        nilt_rmse = float(np.sqrt(np.mean((nilt_result['f_eval'] - f_analytical) ** 2)))
    else:
        nilt_rmse = float('inf')

    print(f"  NILT:  N={nilt_result['N']}, eps_im={nilt_result['eps_im']:.2e}, "
          f"RMSE={nilt_rmse:.2e}, time={nilt_result['timing_median_us']:.1f} us")

    # Thermodynamic analysis
    deriv_op = ex._spectral.build_derivative_operator(1, L, N)
    L_op = lin_op_fn(deriv_op)
    thermo = thermodynamic_cutoff(L_op, dt_etdrk, n_steps)

    print(f"  Thermal: {thermo['fraction_recoverable']*100:.1f}% modes recoverable")

    return ComparisonResult(
        problem_name="advection_diffusion_1d",
        nilt_rmse=nilt_rmse,
        nilt_time_us=nilt_result['timing_median_us'],
        nilt_N=nilt_result['N'],
        nilt_eps_im=nilt_result['eps_im'],
        etdrk_rmse=etdrk_rmse,
        etdrk_time_us=etdrk_time_us,
        etdrk_dt=dt_etdrk,
        etdrk_n_steps=n_steps,
        etdrk_N_spatial=N,
        k_max_thermal=params.k_max_thermal,
        fraction_recoverable=thermo['fraction_recoverable'],
    )


def run_all_linear_benchmarks():
    """Run all linear comparison benchmarks and print summary table."""
    results = []
    results.append(benchmark_diffusion_1d())
    results.append(benchmark_advection_diffusion_1d())

    print(f"\n{'='*80}")
    print("SUMMARY: Linear Head-to-Head (NILT-CFL vs ETDRK)")
    print(f"{'='*80}")
    print(f"{'Problem':<25} {'NILT RMSE':>10} {'NILT us':>10} "
          f"{'ETDRK RMSE':>10} {'ETDRK us':>10} {'Thermal%':>10}")
    print("-" * 80)
    for r in results:
        print(f"{r.problem_name:<25} {r.nilt_rmse:>10.2e} {r.nilt_time_us:>10.1f} "
              f"{r.etdrk_rmse:>10.2e} {r.etdrk_time_us:>10.1f} "
              f"{r.fraction_recoverable*100:>9.1f}%")


if __name__ == "__main__":
    run_all_linear_benchmarks()
