"""
Generate all paper figures from benchmark results.

Produces PDF figures in paper/figures/ for inclusion in the LaTeX manuscript.

Usage:
    python benchmarks/generate_figures.py           # All figures
    python benchmarks/generate_figures.py --thermal  # Thermal decay only
    python benchmarks/generate_figures.py --nonlinear
    python benchmarks/generate_figures.py --linear
"""

from __future__ import annotations

import sys
import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

# Paths
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.expanduser("~/exponax"))
sys.path.insert(0, os.path.expanduser("~/nilt-cfl"))

FIGURE_DIR = os.path.join(os.path.dirname(__file__), '..', 'paper', 'figures')
os.makedirs(FIGURE_DIR, exist_ok=True)

# JCP-friendly style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
})


# ======================================================================
# Figure 1: Thermodynamic floor — spectral energy decay
# ======================================================================

def figure_thermal_decay():
    """
    The showpiece figure. Shows spectral energy per mode decaying over time,
    crossing below k_B*T threshold. Predicted crossing times vs actual.
    """
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    import exponax as ex
    from exponax._spectral import fft
    from exponax.cfl.thermodynamic import K_BOLTZMANN

    nu = 1.0
    L = 2 * np.pi
    N = 256
    dt = 0.01
    T_phys = 300.0
    P_thermal = K_BOLTZMANN * T_phys

    stepper = ex.stepper.Diffusion(
        num_spatial_dims=1, domain_extent=L, num_points=N,
        dt=dt, diffusivity=nu,
    )

    x = jnp.linspace(0, L, N, endpoint=False)
    modes = [1, 2, 5, 10, 20, 40]
    amplitudes = [1.0, 0.8, 0.5, 0.3, 0.2, 0.1]

    u0 = jnp.zeros_like(x)
    for k, A in zip(modes, amplitudes):
        u0 = u0 + A * jnp.sin(k * x)
    u0 = u0[None, :]

    # Collect power spectra over time
    n_total_steps = 1500
    record_every = 10
    times = []
    mode_powers = {k: [] for k in modes}

    u = u0
    for step in range(n_total_steps + 1):
        if step % record_every == 0:
            t_current = step * dt
            times.append(t_current)
            u_hat = fft(u, num_spatial_dims=1)
            power = np.array(jnp.abs(u_hat[0]) ** 2)
            for k in modes:
                mode_powers[k].append(float(power[k]))
        if step < n_total_steps:
            u = stepper(u)

    times = np.array(times)

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2), gridspec_kw={'width_ratios': [3, 2]})

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(modes)))

    # Left panel: Power vs time
    for i, (k, A) in enumerate(zip(modes, amplitudes)):
        pw = np.array(mode_powers[k])
        pw_clipped = np.maximum(pw, 1e-100)
        ax1.semilogy(times, pw_clipped, color=colors[i], label=f'$k={k}$')

    ax1.axhline(P_thermal, color='red', linestyle='--', linewidth=1.0, label=r'$k_\mathrm{B}T$')

    # Add crossing time markers
    for i, (k, A) in enumerate(zip(modes, amplitudes)):
        initial_p = A**2 * (N/2)**2
        if initial_p > P_thermal:
            t_cross = np.log(initial_p / P_thermal) / (2 * nu * k**2)
            if t_cross < times[-1]:
                ax1.axvline(t_cross, color=colors[i], linestyle=':', alpha=0.5, linewidth=0.8)

    ax1.set_xlabel('Time $t$')
    ax1.set_ylabel('Spectral power $P_k(t)$')
    ax1.set_ylim(1e-100, 1e6)
    ax1.set_xlim(0, times[-1])
    ax1.legend(loc='upper right', ncol=2, framealpha=0.9)
    ax1.set_title('(a) Spectral energy decay')

    # Right panel: Number of surviving modes vs time
    surviving = []
    for j, t in enumerate(times):
        n_surv = sum(1 for k in modes if mode_powers[k][j] > P_thermal)
        surviving.append(n_surv)

    ax2.step(times, surviving, color='black', where='post', linewidth=1.5)

    # Predicted k_max_thermal
    t_pred = np.linspace(0.001, times[-1], 200)
    P0 = max(A**2 * (N/2)**2 for A in amplitudes)
    k_max_pred = np.sqrt(np.log(P0 / P_thermal) / (2 * nu * t_pred))
    # Count how many of our seeded modes are below k_max
    n_predicted = []
    for km in k_max_pred:
        n_predicted.append(sum(1 for k in modes if k <= km))
    ax2.plot(t_pred, n_predicted, 'r--', linewidth=1.0, label=r'$k_\mathrm{max}^\mathrm{thermal}(t)$ prediction')

    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel('Surviving modes')
    ax2.set_ylim(-0.5, len(modes) + 0.5)
    ax2.set_xlim(0, times[-1])
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_title('(b) Mode survival count')

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'thermal_decay.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ======================================================================
# Figure 2: CFL-tuned vs manual dt — accuracy comparison
# ======================================================================

def figure_nonlinear_accuracy():
    """
    Bar chart comparing RMSE for CFL-tuned vs default vs aggressive dt,
    for Burgers and KS equations.
    """
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    from benchmarks.nonlinear_cfl import benchmark_burgers, benchmark_ks

    print("  Running Burgers benchmark...")
    r_burg = benchmark_burgers(t_end=1.0)
    print("  Running KS benchmark...")
    r_ks = benchmark_ks(t_end=10.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3), sharey=True)

    labels = ['CFL-tuned', 'Default', 'Aggressive']
    x_pos = np.arange(len(labels))
    width = 0.6

    # Burgers
    vals_burg = [r_burg.rmse_cfl, r_burg.rmse_default, r_burg.rmse_aggressive]
    colors_burg = ['#2196F3', '#9E9E9E', '#F44336']
    bars1 = ax1.bar(x_pos, vals_burg, width, color=colors_burg, edgecolor='black', linewidth=0.5)
    ax1.set_yscale('log')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, rotation=15, ha='right')
    ax1.set_ylabel('RMSE')
    ax1.set_title(f'(a) Burgers ($\\Delta t_{{\\mathrm{{CFL}}}}={r_burg.dt_cfl:.3f}$)')

    # Add dt annotations
    dts_burg = [r_burg.dt_cfl, r_burg.dt_default, r_burg.dt_aggressive]
    for bar, val, dti in zip(bars1, vals_burg, dts_burg):
        ax1.text(bar.get_x() + bar.get_width()/2., val * 2,
                 f'{val:.1e}', ha='center', va='bottom', fontsize=7)

    # KS
    vals_ks = [r_ks.rmse_cfl, r_ks.rmse_default, r_ks.rmse_aggressive]
    bars2 = ax2.bar(x_pos, vals_ks, width, color=colors_burg, edgecolor='black', linewidth=0.5)
    ax2.set_yscale('log')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=15, ha='right')
    ax2.set_title(f'(b) KS ($\\Delta t_{{\\mathrm{{CFL}}}}={r_ks.dt_cfl:.4f}$)')

    for bar, val in zip(bars2, vals_ks):
        ax2.text(bar.get_x() + bar.get_width()/2., val * 2,
                 f'{val:.1e}', ha='center', va='bottom', fontsize=7)

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'nonlinear_accuracy.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ======================================================================
# Figure 3: Precision independence (float32 vs float64)
# ======================================================================

def figure_precision_comparison():
    """
    Surviving modes vs time for float32 and float64, plus analytical prediction.
    Demonstrates thermodynamic floor is physical, not numerical.

    Uses a manual spectral diffusion step to ensure genuine float32 arithmetic
    (exponax's stepper promotes to float64 internally).
    """
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)

    from exponax.cfl.thermodynamic import K_BOLTZMANN

    nu = 1.0
    L = 2 * np.pi
    N = 256
    dt = 0.01
    T_phys = 300.0
    P_thermal = K_BOLTZMANN * T_phys

    x_64 = jnp.linspace(0, L, N, endpoint=False)
    modes = [1, 2, 5, 10, 20, 40, 60, 80, 100]
    amplitudes = [1.0, 0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]

    # Build initial condition in float64
    u0_64 = jnp.zeros(N, dtype=jnp.float64)
    for k, A in zip(modes, amplitudes):
        u0_64 = u0_64 + A * jnp.sin(k * x_64)

    # Build spectral multiplier for one diffusion step: exp(-nu*k^2*dt)
    wavenumbers = jnp.fft.rfftfreq(N, d=L/(2*np.pi*N))
    k_vals = wavenumbers * (2 * np.pi * N / L)  # physical wavenumbers

    # Float64 multiplier
    factor_64 = jnp.exp(-nu * k_vals**2 * dt).astype(jnp.complex128)

    # Float32 multiplier (genuinely float32)
    k_32 = k_vals.astype(jnp.float32)
    factor_32 = jnp.exp(-nu * k_32**2 * jnp.float32(dt)).astype(jnp.complex64)

    total_steps = 1000
    check_every = 50

    def count_surviving(u_hat, p_thermal):
        """Count modes above thermal floor, only among seeded modes."""
        power = jnp.abs(u_hat) ** 2
        count = 0
        for k in modes:
            if k < len(power) and float(power[k]) > p_thermal:
                count += 1
        return count

    # Float64 simulation
    u_hat_64 = jnp.fft.rfft(u0_64)
    surviving_64 = []
    check_times = []
    for step in range(total_steps + 1):
        if step % check_every == 0:
            check_times.append(step * dt)
            surviving_64.append(count_surviving(u_hat_64, P_thermal))
        if step < total_steps:
            u_hat_64 = u_hat_64 * factor_64

    # Float32 simulation (genuinely float32 throughout)
    u0_32 = u0_64.astype(jnp.float32)
    u_hat_32 = jnp.fft.rfft(u0_32)  # complex64
    surviving_32 = []
    for step in range(total_steps + 1):
        if step % check_every == 0:
            surviving_32.append(count_surviving(u_hat_32, P_thermal))
        if step < total_steps:
            u_hat_32 = u_hat_32 * factor_32

    # Analytical prediction: count seeded modes with P_k(0)*exp(-2*nu*k^2*t) > kBT
    check_times = np.array(check_times)
    surviving_analytical = []
    for t in check_times:
        count = 0
        for k, A in zip(modes, amplitudes):
            P0 = (A * N / 2) ** 2  # FFT power scaling
            P_t = P0 * np.exp(-2 * nu * k**2 * t)
            if P_t > P_thermal:
                count += 1
        surviving_analytical.append(count)

    fig, ax = plt.subplots(figsize=(4.5, 3))

    # Analytical prediction (background)
    ax.step(check_times, surviving_analytical, '-', color='#BDBDBD', where='post',
            linewidth=3.0, alpha=0.8, zorder=1, label='Analytical')

    # Float64: filled blue circles
    ax.scatter(check_times, surviving_64, marker='o', s=30, color='#2196F3',
               edgecolors='black', linewidths=0.5, zorder=4, label='float64')

    # Float32: open red squares, slight offset for visibility
    offset = (check_times[-1] - check_times[0]) * 0.008
    ax.scatter(check_times + offset, surviving_32, marker='s', s=50,
               facecolors='none', edgecolors='#F44336', linewidths=1.2,
               zorder=5, label='float32')

    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Surviving seeded modes')
    ax.legend(loc='upper right')
    ax.set_title('Precision independence of thermodynamic floor')
    ax.set_xlim(0, check_times[-1])
    ax.set_ylim(-0.5, len(modes) + 0.5)

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'precision_comparison.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")

    # Print comparison for verification
    print(f"    P_thermal = {P_thermal:.2e}")
    print(f"    Checkpoints where f32 != f64: ", end="")
    diffs = [i for i, (a, b) in enumerate(zip(surviving_64, surviving_32)) if a != b]
    print(diffs if diffs else "None (identical)")


# ======================================================================
# Figure 4: Three-tier feasibility region diagram
# ======================================================================

def figure_feasibility_region():
    """
    Schematic showing the three-tier CFL hierarchy as nested feasibility
    regions in (dt, N) space.
    """
    from exponax.cfl.thermodynamic import K_BOLTZMANN

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    nu = 0.01
    L = 2 * np.pi
    C_p = 8.0  # ETDRK4 stability radius
    T_phys = 300.0
    t_sim = 1.0  # simulation time for thermodynamic estimate

    N_vals = np.linspace(32, 512, 200)

    # Tier 1: Thermodynamic ceiling
    # k_max_thermal(t) = sqrt(ln(P0/kBT) / (2*nu*t))
    # P0 ~ (N/2)^2 for unit-amplitude IC with N-point FFT
    P0 = (256.0 / 2) ** 2  # representative initial spectral power
    P_thermal = K_BOLTZMANN * T_phys
    k_max_thermal = np.sqrt(np.log(P0 / P_thermal) / (2 * nu * t_sim))
    N_thermal = 2 * k_max_thermal  # Nyquist: N >= 2*k_max

    # Tier 3: Resolution — dt_max = C_p / (nu * (pi*N/L)^2)
    dt_max_res = C_p / (nu * (np.pi * N_vals / L) ** 2)
    dt_max_res = np.clip(dt_max_res, 0, 2.0)

    # Tier 2: Dynamic range — dt <= ln(FLT_MAX) / max Re(L_k)
    # For KS-like operator with unstable modes: schematic constant bound
    dt_max_overflow = np.ones_like(N_vals) * 1.5

    # Shade feasibility regions
    ax.fill_between(N_vals, 0, np.minimum(dt_max_res, dt_max_overflow),
                    alpha=0.15, color='green', label='Tier 3: Resolution feasible')
    ax.fill_between(N_vals, 0, dt_max_overflow,
                    alpha=0.08, color='blue', label='Tier 2: Dynamic range feasible')

    # Tier 1 vertical line
    ax.axvline(N_thermal, color='red', linestyle='--', linewidth=1.5,
               label=f'Tier 1: $k_\\mathrm{{max}}^\\mathrm{{thermal}}$ ($N\\approx{N_thermal:.0f}$)')

    # Shade the "wasted resolution" region to the right of N_thermal
    ax.axvspan(N_thermal, 512, alpha=0.06, color='red')

    ax.plot(N_vals, dt_max_res, 'g-', linewidth=1.2)
    ax.plot(N_vals, dt_max_overflow, 'b-', linewidth=1.2)

    # Mark the CFL-tuned operating point
    N_opt = 256
    dt_opt = C_p / (nu * (np.pi * N_opt / L) ** 2)
    ax.plot(N_opt, dt_opt, 'k*', markersize=10, zorder=5, label=f'CFL-tuned ($N$={N_opt})')

    ax.set_xlabel('Spatial resolution $N$')
    ax.set_ylabel('Time step $\\Delta t$')
    ax.set_yscale('log')
    ax.set_xlim(32, 512)
    ax.set_ylim(1e-4, 2)
    ax.legend(loc='lower left', fontsize=7.5)
    ax.set_title('Three-tier feasibility region')

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'feasibility_region.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ======================================================================
# Figure 5: Linear head-to-head (NILT vs ETDRK)
# ======================================================================

def figure_linear_comparison():
    """
    Accuracy vs cost scatter plot for NILT and ETDRK on linear problems.
    """
    # Updated benchmark data (eps_conv=1e-3):
    # Diffusion: NILT RMSE=1.3e-3 (1869us), ETDRK RMSE=1.7e-16 (1556us)
    # Adv-Diff:  NILT RMSE=8.1e-4 (1593us), ETDRK RMSE=1.7e-16 (1723us)

    fig, ax = plt.subplots(figsize=(4.5, 3.2))

    # NILT points
    ax.scatter([1869], [1.3e-3], marker='o', s=80, color='#2196F3', edgecolors='black',
               linewidths=0.5, zorder=5, label='NILT (Diffusion)')
    ax.scatter([1593], [8.1e-4], marker='s', s=80, color='#2196F3', edgecolors='black',
               linewidths=0.5, zorder=5, label='NILT (Adv-Diff)')

    # ETDRK points
    ax.scatter([1556], [1.7e-16], marker='o', s=80, color='#F44336', edgecolors='black',
               linewidths=0.5, zorder=5, label='ETDRK (Diffusion)')
    ax.scatter([1723], [1.7e-16], marker='s', s=80, color='#F44336', edgecolors='black',
               linewidths=0.5, zorder=5, label='ETDRK (Adv-Diff)')

    # Connect pairs
    ax.annotate('', xy=(1556, 1.7e-16), xytext=(1869, 1.3e-3),
                arrowprops=dict(arrowstyle='->', color='gray', alpha=0.4, lw=1))
    ax.annotate('', xy=(1723, 1.7e-16), xytext=(1593, 8.1e-4),
                arrowprops=dict(arrowstyle='->', color='gray', alpha=0.4, lw=1))

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Wall time ($\\mu$s)')
    ax.set_ylabel('RMSE')
    ax.set_xlim(500, 5000)
    ax.set_ylim(1e-17, 1e-1)
    ax.legend(loc='center left', fontsize=8)
    ax.set_title('Linear: accuracy vs cost')

    # Add annotation
    ax.annotate('NILT: $\\sim$$10^{-3}$', xy=(2000, 5e-3),
                fontsize=8, color='#2196F3')
    ax.annotate('ETDRK: machine $\\varepsilon$', xy=(1100, 5e-16),
                fontsize=8, color='#F44336')

    fig.tight_layout()
    path = os.path.join(FIGURE_DIR, 'linear_comparison.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate paper figures.")
    parser.add_argument("--thermal", action="store_true")
    parser.add_argument("--nonlinear", action="store_true")
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--precision", action="store_true")
    parser.add_argument("--feasibility", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if not any([args.thermal, args.nonlinear, args.linear, args.precision,
                args.feasibility, args.all]):
        args.all = True

    print("Generating paper figures...")
    print(f"Output directory: {os.path.abspath(FIGURE_DIR)}")

    if args.all or args.thermal:
        print("\n[1/5] Thermal decay figure...")
        figure_thermal_decay()

    if args.all or args.precision:
        print("\n[2/5] Precision comparison figure...")
        figure_precision_comparison()

    if args.all or args.feasibility:
        print("\n[3/5] Feasibility region figure...")
        figure_feasibility_region()

    if args.all or args.linear:
        print("\n[4/5] Linear comparison figure...")
        figure_linear_comparison()

    if args.all or args.nonlinear:
        print("\n[5/5] Nonlinear accuracy figure...")
        figure_nonlinear_accuracy()

    print(f"\nAll figures saved to {os.path.abspath(FIGURE_DIR)}")


if __name__ == "__main__":
    main()
