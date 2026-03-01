"""
Pareto front: accuracy vs wall-time and NFE for ETDRK2.

Sweeps dt from aggressive to very conservative, plotting RMSE against
both wall-clock time and number of function evaluations (NFE).
Marks where Algorithm 2's CFL-tuned dt lands on the Pareto front.

Uses jax.lax.fori_loop for fast JIT-compiled timestepping.
"""

from __future__ import annotations

import sys
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.expanduser("~/exponax"))

import exponax as ex
from exponax._spectral import build_laplace_operator
from exponax.cfl import tune_etdrk_params

FIGURE_DIR = os.path.join(os.path.dirname(__file__), '..', 'paper', 'figures')
os.makedirs(FIGURE_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 11,
    'axes.titlesize': 11, 'legend.fontsize': 9, 'xtick.labelsize': 9,
    'ytick.labelsize': 9, 'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'lines.linewidth': 1.5, 'lines.markersize': 5,
})


def _run_fori(stepper, u0, n_steps, n_timing=10):
    """Run stepper n_steps times using jax.lax.fori_loop."""
    @jax.jit
    def run(u):
        def body(i, u):
            return stepper(u)
        return jax.lax.fori_loop(0, n_steps, body, u)

    u = run(u0)
    _ = jax.block_until_ready(u)

    times = []
    for _ in range(n_timing):
        t0 = time.perf_counter()
        u = run(u0)
        _ = jax.block_until_ready(u)
        times.append((time.perf_counter() - t0) * 1e3)

    return u, float(np.median(times))


def pareto_burgers():
    """Pareto front for Burgers equation."""
    nu, L, N, t_end = 0.01, 2 * np.pi, 256, 1.0
    x = jnp.linspace(0, L, N, endpoint=False)
    u0 = jnp.sin(x)[None, :]

    def lin_op_fn(deriv_op):
        return nu * build_laplace_operator(deriv_op)

    params = tune_etdrk_params(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        t_end=t_end, linear_operator_fn=lin_op_fn,
        nonlinear_type='quadratic', etdrk_order=2,
    )
    dt_cfl = params.dt

    n_ref = 10000
    stepper_ref = ex.stepper.Burgers(num_spatial_dims=1, domain_extent=L,
        num_points=N, dt=t_end/n_ref, diffusivity=nu, order=2)
    u_ref, _ = _run_fori(stepper_ref, u0, n_ref, n_timing=1)
    ref = np.array(u_ref)

    dt_values = np.logspace(np.log10(0.002), np.log10(0.8), 18)
    results = []

    for dt_test in dt_values:
        n_steps = max(int(np.ceil(t_end / dt_test)), 1)
        dt_actual = t_end / n_steps
        nfe = n_steps * 2

        stepper = ex.stepper.Burgers(num_spatial_dims=1, domain_extent=L,
            num_points=N, dt=dt_actual, diffusivity=nu, order=2)
        u, wall_ms = _run_fori(stepper, u0, n_steps)
        rmse = float(np.sqrt(np.mean((np.array(u) - ref) ** 2)))

        results.append({'dt': dt_actual, 'n_steps': n_steps, 'nfe': nfe,
                        'wall_ms': wall_ms, 'rmse': rmse})
        print(f"  dt={dt_actual:.4f}, NFE={nfe:>5d}, wall={wall_ms:>7.1f}ms, RMSE={rmse:.2e}")

    # Run exact CFL dt as separate point
    n_cfl = max(int(np.ceil(t_end / dt_cfl)), 1)
    dt_cfl_actual = t_end / n_cfl
    nfe_cfl = n_cfl * 2
    stepper_cfl = ex.stepper.Burgers(num_spatial_dims=1, domain_extent=L,
        num_points=N, dt=dt_cfl_actual, diffusivity=nu, order=2)
    u_cfl, wall_cfl = _run_fori(stepper_cfl, u0, n_cfl)
    rmse_cfl = float(np.sqrt(np.mean((np.array(u_cfl) - ref) ** 2)))
    cfl_result = {'dt': dt_cfl_actual, 'n_steps': n_cfl, 'nfe': nfe_cfl,
                  'wall_ms': wall_cfl, 'rmse': rmse_cfl}
    print(f"  CFL: dt={dt_cfl_actual:.4f}, NFE={nfe_cfl:>5d}, wall={wall_cfl:>7.1f}ms, RMSE={rmse_cfl:.2e}")

    return results, dt_cfl, cfl_result


def pareto_ks():
    """Pareto front for Kuramoto-Sivashinsky."""
    L, N, t_end = 60.0, 128, 10.0
    x = jnp.linspace(0, L, N, endpoint=False)
    u0 = (jnp.sin(2 * np.pi * x / L) + 0.5 * jnp.sin(4 * np.pi * x / L))[None, :]

    def lin_op_fn(deriv_op):
        return (-1.0 * build_laplace_operator(deriv_op, order=2)
                - 1.0 * build_laplace_operator(deriv_op, order=4))

    params = tune_etdrk_params(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        t_end=t_end, linear_operator_fn=lin_op_fn,
        nonlinear_type='quadratic', etdrk_order=2,
    )
    dt_cfl = params.dt

    n_ref = 50000
    stepper_ref = ex.stepper.KuramotoSivashinskyConservative(
        num_spatial_dims=1, domain_extent=L, num_points=N, dt=t_end/n_ref, order=2)
    u_ref, _ = _run_fori(stepper_ref, u0, n_ref, n_timing=1)
    ref = np.array(u_ref)

    dt_values = np.logspace(np.log10(0.001), np.log10(1.0), 15)
    results = []

    for dt_test in dt_values:
        n_steps = max(int(np.ceil(t_end / dt_test)), 1)
        dt_actual = t_end / n_steps
        nfe = n_steps * 2

        stepper = ex.stepper.KuramotoSivashinskyConservative(
            num_spatial_dims=1, domain_extent=L, num_points=N, dt=dt_actual, order=2)
        u, wall_ms = _run_fori(stepper, u0, n_steps, n_timing=5)
        rmse = float(np.sqrt(np.mean((np.array(u) - ref) ** 2)))

        results.append({'dt': dt_actual, 'n_steps': n_steps, 'nfe': nfe,
                        'wall_ms': wall_ms, 'rmse': rmse})
        print(f"  dt={dt_actual:.4f}, NFE={nfe:>6d}, wall={wall_ms:>7.1f}ms, RMSE={rmse:.2e}")

    # Run exact CFL dt as separate point
    n_cfl = max(int(np.ceil(t_end / dt_cfl)), 1)
    dt_cfl_actual = t_end / n_cfl
    nfe_cfl = n_cfl * 2
    stepper_cfl = ex.stepper.KuramotoSivashinskyConservative(
        num_spatial_dims=1, domain_extent=L, num_points=N, dt=dt_cfl_actual, order=2)
    u_cfl, wall_cfl = _run_fori(stepper_cfl, u0, n_cfl, n_timing=5)
    rmse_cfl = float(np.sqrt(np.mean((np.array(u_cfl) - ref) ** 2)))
    cfl_result = {'dt': dt_cfl_actual, 'n_steps': n_cfl, 'nfe': nfe_cfl,
                  'wall_ms': wall_cfl, 'rmse': rmse_cfl}
    print(f"  CFL: dt={dt_cfl_actual:.4f}, NFE={nfe_cfl:>6d}, wall={wall_cfl:>7.1f}ms, RMSE={rmse_cfl:.2e}")

    return results, dt_cfl, cfl_result


def plot_pareto(results_burg, dt_cfl_burg, cfl_burg, results_ks, dt_cfl_ks, cfl_ks):
    """Plot 2x2 Pareto front: (wall-time, NFE) x (Burgers, KS)."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.5))

    for col, (results, dt_cfl, cfl_r, name) in enumerate([
        (results_burg, dt_cfl_burg, cfl_burg, 'Burgers'),
        (results_ks, dt_cfl_ks, cfl_ks, 'KS'),
    ]):
        wall = [r['wall_ms'] for r in results]
        nfe = [r['nfe'] for r in results]
        rmse = [r['rmse'] for r in results]

        # Top row: RMSE vs wall time
        ax = axes[0, col]
        ax.loglog(wall, rmse, 'o-', color='#607D8B', markersize=4, linewidth=1,
                  label='$\\Delta t$ sweep', zorder=3)
        ax.loglog(cfl_r['wall_ms'], cfl_r['rmse'], '*', color='#F44336',
                  markersize=14, markeredgecolor='black', markeredgewidth=0.8,
                  zorder=5, label=f'CFL-tuned ($\\Delta t$={dt_cfl:.4f})')
        ax.set_xlabel('Wall time (ms)')
        ax.set_ylabel('RMSE')
        ax.legend(fontsize=7.5, loc='upper right')
        ax.set_title(f'({"a" if col == 0 else "b"}) {name}: RMSE vs wall time')

        # Bottom row: RMSE vs NFE
        ax = axes[1, col]
        ax.loglog(nfe, rmse, 's-', color='#607D8B', markersize=4, linewidth=1,
                  label='$\\Delta t$ sweep', zorder=3)
        ax.loglog(cfl_r['nfe'], cfl_r['rmse'], '*', color='#F44336',
                  markersize=14, markeredgecolor='black', markeredgewidth=0.8,
                  zorder=5, label=f'CFL-tuned (NFE={cfl_r["nfe"]})')
        ax.set_xlabel('NFE (function evaluations)')
        ax.set_ylabel('RMSE')
        ax.legend(fontsize=7.5, loc='upper right')
        ax.set_title(f'({"c" if col == 0 else "d"}) {name}: RMSE vs NFE')

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'pareto_front.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"\n  Saved: {path}")


def main():
    print("Generating Pareto front figures...")
    print("\n[1/2] Burgers Pareto front...")
    r_burg, dt_burg, cfl_burg = pareto_burgers()
    print("\n[2/2] KS Pareto front...")
    r_ks, dt_ks, cfl_ks = pareto_ks()
    plot_pareto(r_burg, dt_burg, cfl_burg, r_ks, dt_ks, cfl_ks)
    print("\nDone.")


if __name__ == "__main__":
    main()
