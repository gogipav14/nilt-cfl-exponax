"""
Reaction-diffusion benchmark problems.

Multi-component systems where CFL conditions interact across channels.
These represent pattern formation and phase separation dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class ReactionProblem:
    """Container for a reaction-diffusion benchmark."""
    name: str
    description: str

    # ETDRK configuration
    num_spatial_dims: int
    domain_extent: float
    num_points: int
    num_channels: int
    etdrk_order: int

    # Stepper factory
    stepper_factory: Callable
    # Initial condition
    initial_condition_fn: Callable

    # Nonlinearity
    nonlinear_type: str
    dealiasing_fraction: float

    # Simulation
    t_end: float
    dt_reference: float
    stepper_class: str

    # Expected behavior
    expected_pattern: str


def _fisher_kpp_factory(domain_extent, num_points, diffusivity=0.01, reaction_rate=1.0):
    """Factory for Fisher-KPP stepper."""
    from exponax.stepper.reaction import FisherKPP
    def factory(dt):
        return FisherKPP(
            num_spatial_dims=1,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            diffusivity=diffusivity,
            reactivity=reaction_rate,
            order=2,
        )
    return factory


def _allen_cahn_factory(domain_extent, num_points, diffusivity=0.01):
    """Factory for Allen-Cahn stepper."""
    from exponax.stepper.reaction import AllenCahn
    def factory(dt):
        return AllenCahn(
            num_spatial_dims=1,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            diffusivity=diffusivity,
            order=2,
        )
    return factory


def _gray_scott_factory(domain_extent, num_points):
    """Factory for Gray-Scott stepper."""
    from exponax.stepper.reaction import GrayScott
    def factory(dt):
        return GrayScott(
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

FISHER_KPP_1D = ReactionProblem(
    name="fisher_kpp_1d",
    description="Fisher-KPP: u_t = D u_xx + r u(1-u), traveling wave fronts",
    num_spatial_dims=1,
    domain_extent=10.0,
    num_points=256,
    num_channels=1,
    etdrk_order=2,
    stepper_factory=_fisher_kpp_factory(10.0, 256),
    initial_condition_fn=lambda x: 0.5 * (1 - jnp.tanh(5 * (x - 5.0))),
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=5.0,
    dt_reference=0.01,
    stepper_class="FisherKPP",
    expected_pattern="traveling_wave",
)

ALLEN_CAHN_1D = ReactionProblem(
    name="allen_cahn_1d",
    description="Allen-Cahn: u_t = D u_xx + u - u^3, phase separation",
    num_spatial_dims=1,
    domain_extent=10.0,
    num_points=256,
    num_channels=1,
    etdrk_order=2,
    stepper_factory=_allen_cahn_factory(10.0, 256),
    initial_condition_fn=lambda x: 0.1 * jnp.sin(2 * np.pi * x / 10.0),
    nonlinear_type='cubic',
    dealiasing_fraction=1.0 / 2.0,
    t_end=10.0,
    dt_reference=0.01,
    stepper_class="AllenCahn",
    expected_pattern="phase_separation",
)

GRAY_SCOTT_1D = ReactionProblem(
    name="gray_scott_1d",
    description="Gray-Scott: Turing patterns via reaction-diffusion",
    num_spatial_dims=1,
    domain_extent=2.5,
    num_points=256,
    num_channels=2,
    etdrk_order=2,
    stepper_factory=_gray_scott_factory(2.5, 256),
    initial_condition_fn=lambda x: jnp.stack([
        1.0 - 0.5 * jnp.exp(-100 * (x - 1.25)**2),  # u component
        0.25 * jnp.exp(-100 * (x - 1.25)**2),         # v component
    ]),
    nonlinear_type='quadratic',
    dealiasing_fraction=2.0 / 3.0,
    t_end=1000.0,
    dt_reference=1.0,
    stepper_class="GrayScott",
    expected_pattern="turing_spots",
)


def get_reaction_problems() -> dict[str, ReactionProblem]:
    """Get all reaction-diffusion benchmark problems."""
    return {
        "fisher_kpp_1d": FISHER_KPP_1D,
        "allen_cahn_1d": ALLEN_CAHN_1D,
        "gray_scott_1d": GRAY_SCOTT_1D,
    }
