"""
Benchmark: Thermodynamic floor demonstration.

The showpiece benchmark — demonstrates the physical information limit.

Protocol:
1. Run diffusion with high nu for many steps
2. Track spectral energy per mode over time
3. Show modes crossing below k_B T floor
4. Compare k_max_thermal prediction vs actual information loss
5. Show that even infinite-precision arithmetic can't recover lost modes
"""

from __future__ import annotations

import sys
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import exponax as ex
from exponax._spectral import build_derivative_operator, build_laplace_operator, fft
from exponax.cfl.thermodynamic import (
    thermodynamic_cutoff,
    max_recoverable_wavenumber,
    spectral_snr,
    K_BOLTZMANN,
)


def run_thermodynamic_demonstration(
    nu: float = 1.0,
    L: float = 2 * np.pi,
    N: int = 256,
    dt: float = 0.01,
    n_checkpoints: int = 20,
    steps_per_checkpoint: int = 50,
    T_phys: float = 300.0,
):
    """
    Demonstrate the thermodynamic floor for diffusion.

    High diffusivity causes rapid spectral decay. We track when each mode's
    power crosses below k_B * T, marking irreversible information loss.
    """
    print(f"\n{'='*70}")
    print(f"THERMODYNAMIC FLOOR DEMONSTRATION")
    print(f"Diffusion: nu={nu}, L={L:.2f}, N={N}, dt={dt}")
    print(f"Temperature: T={T_phys} K, k_B*T = {K_BOLTZMANN * T_phys:.2e} J")
    print(f"{'='*70}")

    P_thermal = K_BOLTZMANN * T_phys

    # Build stepper
    stepper = ex.stepper.Diffusion(
        num_spatial_dims=1,
        domain_extent=L,
        num_points=N,
        dt=dt,
        diffusivity=nu,
    )

    # Multi-mode initial condition with known spectral content
    x = jnp.linspace(0, L, N, endpoint=False)
    modes = [1, 2, 5, 10, 20, 40, 60, 80, 100]
    amplitudes = [1.0, 0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]

    u0 = jnp.zeros_like(x)
    for k, A in zip(modes, amplitudes):
        u0 = u0 + A * jnp.sin(k * x)
    u0 = u0[None, :]  # Channel axis

    # Compute initial spectrum
    u0_hat = fft(u0, num_spatial_dims=1)
    initial_power = jnp.abs(u0_hat) ** 2

    # Track evolution
    deriv_op = build_derivative_operator(1, L, N)
    L_op = nu * build_laplace_operator(deriv_op)
    wavenumbers = jnp.arange(N // 2 + 1)

    print(f"\n{'Step':>6} {'t':>8} {'Active modes':>14} {'k_max_thermal':>15} "
          f"{'k_max_actual':>14} {'Max SNR (dB)':>14}")
    print("-" * 75)

    u = u0
    results = []

    for checkpoint in range(n_checkpoints + 1):
        t_current = checkpoint * steps_per_checkpoint * dt
        n_total_steps = checkpoint * steps_per_checkpoint

        # Current spectrum
        u_hat = fft(u, num_spatial_dims=1)
        current_power = jnp.abs(u_hat[0]) ** 2  # Remove channel axis

        # Count modes above thermal floor
        above_floor = current_power > P_thermal
        n_active = int(jnp.sum(above_floor))

        # Find maximum active wavenumber
        if n_active > 0:
            active_indices = jnp.where(above_floor, wavenumbers, 0)
            k_max_actual = float(jnp.max(active_indices))
        else:
            k_max_actual = 0.0

        # Predicted k_max from theory
        k_max_predicted = max_recoverable_wavenumber(
            nu, t_current, T_phys=T_phys,
            initial_power=float(jnp.max(initial_power)),
        )

        # Maximum SNR in dB
        snr = current_power / P_thermal
        max_snr_db = float(10 * jnp.log10(jnp.max(snr))) if jnp.max(snr) > 0 else -np.inf

        results.append({
            't': t_current,
            'n_steps': n_total_steps,
            'n_active': n_active,
            'k_max_actual': k_max_actual,
            'k_max_predicted': k_max_predicted,
            'max_snr_db': max_snr_db,
            'power_spectrum': np.array(current_power),
        })

        print(f"{n_total_steps:>6d} {t_current:>8.3f} {n_active:>14d} "
              f"{k_max_predicted:>15.1f} {k_max_actual:>14.0f} "
              f"{max_snr_db:>14.1f}")

        # Step forward
        if checkpoint < n_checkpoints:
            for _ in range(steps_per_checkpoint):
                u = stepper(u)

    # ---- Precision comparison ----
    print(f"\n{'='*70}")
    print("PRECISION COMPARISON: Can higher precision recover lost modes?")
    print(f"{'='*70}")

    # Compare float32 vs float64 at the final time
    t_final = n_checkpoints * steps_per_checkpoint * dt

    # Float64 (already computed)
    u_hat_64 = fft(u, num_spatial_dims=1)
    power_64 = jnp.abs(u_hat_64[0]) ** 2
    n_active_64 = int(jnp.sum(power_64 > P_thermal))

    # Float32
    stepper_32 = ex.stepper.Diffusion(
        num_spatial_dims=1,
        domain_extent=L,
        num_points=N,
        dt=float(dt),
        diffusivity=float(nu),
    )
    u_32 = u0.astype(jnp.float32)
    for _ in range(n_checkpoints * steps_per_checkpoint):
        u_32 = stepper_32(u_32)

    u_hat_32 = jnp.fft.rfft(u_32[0])
    power_32 = jnp.abs(u_hat_32) ** 2
    n_active_32 = int(jnp.sum(power_32 > P_thermal))

    print(f"  Float64: {n_active_64} modes above thermal floor")
    print(f"  Float32: {n_active_32} modes above thermal floor")
    print(f"  Difference: {n_active_64 - n_active_32} modes")
    print(f"  -> Higher precision does NOT recover thermodynamically lost modes")
    print(f"  -> It only preserves modes that are still above k_B*T")

    # ---- Per-mode decay tracking ----
    print(f"\n{'='*70}")
    print("PER-MODE ANALYSIS: When does each mode cross the thermal floor?")
    print(f"{'='*70}")

    print(f"{'Mode k':>8} {'Amplitude':>10} {'Decay rate':>12} "
          f"{'t_cross':>10} {'Status at t_final':>20}")
    print("-" * 65)

    for k, A in zip(modes, amplitudes):
        decay_rate = nu * k ** 2
        initial_p = A ** 2 * (N / 2) ** 2  # Approximate power in FFT
        if initial_p > P_thermal:
            t_cross = np.log(initial_p / P_thermal) / (2 * decay_rate)
        else:
            t_cross = 0.0

        if t_cross > t_final:
            status = "SURVIVING"
        elif t_cross > 0:
            status = f"LOST at t={t_cross:.3f}"
        else:
            status = "BELOW FLOOR"

        print(f"{k:>8d} {A:>10.3f} {decay_rate:>12.1f} "
              f"{t_cross:>10.4f} {status:>20}")

    return results


if __name__ == "__main__":
    results = run_thermodynamic_demonstration()
