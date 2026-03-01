"""
Nonlinear benchmark problems — ETDRK only (NILT cannot handle these).

These problems demonstrate the CFL framework's utility for automatic dt
selection in the nonlinear regime where exponax currently requires manual tuning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import jax.numpy as jnp
import numpy as np


@dataclass
class NonlinearProblem:
    """Container for a nonlinear PDE benchmark."""
    name: str
    description: str

    # ETDRK configuration
    num_spatial_dims: int
    domain_extent: float
    num_points: int
    etdrk_order: int

    # Stepper factory: callable(dt) -> BaseStepper
    stepper_factory: Callable
    # Initial condition: callable(x) -> u0
    initial_condition_fn: Callable
    # Analytical solution (if available)
    analytical_solution_fn: Optional[Callable]

    # Physical parameters
    nonlinear_type: str         # 'quadratic', 'cubic'
    dealiasing_fraction: float  # 2/3 for quadratic, 1/2 for cubic

    # Simulation parameters
    t_end: float
    dt_reference: float   # Known-good dt for reference solution

    # Exponax stepper class name (for documentation)
    stepper_class: str


def _burgers_factory(domain_extent, num_points, diffusivity=0.01):
    """Factory for Burgers stepper with given dt."""
    from exponax.stepper import Burgers
    def factory(dt):
        return Burgers(
            num_spatial_dims=1,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            diffusivity=diffusivity,
            order=2,
        )
    return factory


def _kdv_factory(domain_extent, num_points, dispersivity=1.0, hyper_diffusivity=0.01):
    """Factory for KdV stepper."""
    from exponax.stepper import KortewegDeVries
    def factory(dt):
        return KortewegDeVries(
            num_spatial_dims=1,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            dispersivity=dispersivity,
            hyper_diffusivity=hyper_diffusivity,
            order=2,
        )
    return factory


def _ks_factory(domain_extent, num_points):
    """Factory for Kuramoto-Sivashinsky stepper."""
    from exponax.stepper import KuramotoSivashinskyConservative
    def factory(dt):
        return KuramotoSivashinskyConservative(
            num_spatial_dims=1,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            order=2,
        )
    return factory


# ============================================================================
# Problem Instances
# ============================================================================

BURGERS_1D = NonlinearProblem(
    name="burgers_1d",
    description="1D Burgers: u_t + 1/2 (u^2)_x = nu u_xx, nu=0.01",
    num_spatial_dims=1,
    domain_extent=2 * np.pi,
    num_points=256,
    etdrk_order=2,
    stepper_factory=_burgers_factory(2 * np.pi, 256, 0.01),
    initial_condition_fn=lambda x: jnp.sin(x),
    analytical_solution_fn=None,  # Cole-Hopf only for specific IC/BCs
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=1.0,
    dt_reference=0.001,
    stepper_class="Burgers",
)

BURGERS_STIFF = NonlinearProblem(
    name="burgers_stiff",
    description="1D Burgers with low viscosity (stiff): nu=0.001",
    num_spatial_dims=1,
    domain_extent=2 * np.pi,
    num_points=512,
    etdrk_order=4,
    stepper_factory=_burgers_factory(2 * np.pi, 512, 0.001),
    initial_condition_fn=lambda x: jnp.sin(x),
    analytical_solution_fn=None,
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=0.5,
    dt_reference=0.0005,
    stepper_class="Burgers",
)

KDV_1D = NonlinearProblem(
    name="kdv_1d",
    description="1D KdV: u_t - 6u u_x + u_xxx = 0 (soliton dynamics)",
    num_spatial_dims=1,
    domain_extent=20.0,
    num_points=256,
    etdrk_order=2,
    stepper_factory=_kdv_factory(20.0, 256),
    initial_condition_fn=lambda x: -2.0 * jnp.cosh(x - 10.0)**(-2),  # Soliton
    analytical_solution_fn=lambda x, t: -2.0 * jnp.cosh(x - 10.0 - 4.0 * t)**(-2),
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=2.0,
    dt_reference=0.01,
    stepper_class="KortewegDeVries",
)

KS_1D = NonlinearProblem(
    name="ks_1d",
    description="1D Kuramoto-Sivashinsky: chaotic dynamics, L=60",
    num_spatial_dims=1,
    domain_extent=60.0,
    num_points=128,
    etdrk_order=2,
    stepper_factory=_ks_factory(60.0, 128),
    initial_condition_fn=lambda x: jnp.sin(2 * np.pi * x / 60.0) + 0.5 * jnp.sin(4 * np.pi * x / 60.0),
    analytical_solution_fn=None,  # Chaotic — no analytical solution
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=50.0,
    dt_reference=0.1,
    stepper_class="KuramotoSivashinskyConservative",
)


def get_nonlinear_problems() -> dict[str, NonlinearProblem]:
    """Get all nonlinear benchmark problems."""
    return {
        "burgers_1d": BURGERS_1D,
        "burgers_stiff": BURGERS_STIFF,
        "kdv_1d": KDV_1D,
        "ks_1d": KS_1D,
    }
