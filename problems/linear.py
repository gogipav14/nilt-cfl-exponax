"""
Linear benchmark problems — shared with NILT-CFL for head-to-head comparison.

These problems can be solved by both NILT (Laplace-domain inversion) and
ETDRK (time stepping), enabling direct method comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import jax.numpy as jnp
import numpy as np
from scipy.special import erfc


@dataclass
class LinearProblem:
    """Container for a linear PDE benchmark."""
    name: str
    description: str

    # ETDRK configuration
    num_spatial_dims: int
    domain_extent: float
    num_points: int
    diffusivity: float
    velocity: float  # 0.0 for pure diffusion

    # Initial condition (callable: x -> u0)
    initial_condition_fn: Callable
    # Analytical solution (callable: (x, t) -> u_exact)
    analytical_solution_fn: Optional[Callable]

    # NILT configuration (for comparison)
    # Laplace-domain transfer function F(s)
    transfer_function: Optional[Callable]
    alpha_c: float    # Abscissa of convergence
    C_tail: float     # Tail envelope constant

    # Physical parameters for thermodynamic analysis
    T_phys: float = 300.0
    initial_power: float = 1.0


def _gaussian_ic(x, center=0.5, width=0.05, amplitude=1.0):
    """Gaussian initial condition on periodic domain."""
    L = x[-1] - x[0] + (x[1] - x[0])
    dx = jnp.minimum(jnp.abs(x - center * L), L - jnp.abs(x - center * L))
    return amplitude * jnp.exp(-dx**2 / (2 * width**2 * L**2))


def _diffusion_analytical(x, t, nu, center=0.5, width=0.05, amplitude=1.0, L=1.0):
    """Analytical solution of diffusion equation with Gaussian IC on periodic domain."""
    if t <= 0:
        return _gaussian_ic(x, center, width, amplitude)
    # Fourier series solution: each mode decays as exp(-nu k^2 t)
    N_modes = 50
    result = jnp.zeros_like(x)
    dx = L / len(x)
    x0 = center * L
    sigma = width * L

    for n in range(-N_modes, N_modes + 1):
        k = 2 * np.pi * n / L
        # Fourier coefficient of Gaussian
        cn = amplitude * sigma * np.sqrt(2 * np.pi) / L * np.exp(-0.5 * (k * sigma)**2)
        result = result + cn * jnp.exp(-nu * k**2 * t) * jnp.exp(1j * k * (x - x0))

    return jnp.real(result)


# ============================================================================
# Problem Instances
# ============================================================================

DIFFUSION_1D = LinearProblem(
    name="diffusion_1d",
    description="1D diffusion (heat equation): u_t = nu * u_xx",
    num_spatial_dims=1,
    domain_extent=2 * np.pi,
    num_points=256,
    diffusivity=0.01,
    velocity=0.0,
    initial_condition_fn=lambda x: jnp.sin(x) + 0.5 * jnp.sin(3 * x),
    analytical_solution_fn=lambda x, t: (
        jnp.exp(-0.01 * t) * jnp.sin(x) +
        0.5 * jnp.exp(-0.01 * 9 * t) * jnp.sin(3 * x)
    ),
    transfer_function=None,  # Multiple modes, not single transfer function
    alpha_c=0.0,
    C_tail=1.5,
)

ADVECTION_DIFFUSION_1D = LinearProblem(
    name="advection_diffusion_1d",
    description="1D advection-diffusion: u_t + c * u_x = nu * u_xx",
    num_spatial_dims=1,
    domain_extent=2 * np.pi,
    num_points=256,
    diffusivity=0.01,
    velocity=1.0,
    initial_condition_fn=lambda x: jnp.sin(x),
    analytical_solution_fn=lambda x, t: (
        jnp.exp(-0.01 * t) * jnp.sin(x - 1.0 * t)
    ),
    transfer_function=None,
    alpha_c=-0.01,  # -nu * k_min^2
    C_tail=1.0,
)

DIFFUSION_HIGH_NU = LinearProblem(
    name="diffusion_high_nu",
    description="1D diffusion with high diffusivity (fast decay for thermal floor demo)",
    num_spatial_dims=1,
    domain_extent=2 * np.pi,
    num_points=256,
    diffusivity=1.0,
    velocity=0.0,
    initial_condition_fn=lambda x: (
        jnp.sin(x) + 0.5 * jnp.sin(5 * x) + 0.25 * jnp.sin(10 * x) +
        0.1 * jnp.sin(20 * x) + 0.05 * jnp.sin(40 * x)
    ),
    analytical_solution_fn=lambda x, t: (
        jnp.exp(-1.0 * t) * jnp.sin(x) +
        0.5 * jnp.exp(-25.0 * t) * jnp.sin(5 * x) +
        0.25 * jnp.exp(-100.0 * t) * jnp.sin(10 * x) +
        0.1 * jnp.exp(-400.0 * t) * jnp.sin(20 * x) +
        0.05 * jnp.exp(-1600.0 * t) * jnp.sin(40 * x)
    ),
    transfer_function=None,
    alpha_c=0.0,
    C_tail=1.0,
    initial_power=1.0,
)


def get_linear_problems() -> dict[str, LinearProblem]:
    """Get all linear benchmark problems."""
    return {
        "diffusion_1d": DIFFUSION_1D,
        "advection_diffusion_1d": ADVECTION_DIFFUSION_1D,
        "diffusion_high_nu": DIFFUSION_HIGH_NU,
    }
