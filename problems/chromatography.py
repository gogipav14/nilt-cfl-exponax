"""
Chromatography benchmark problems for NL-NILT vs ETDRK comparison.

Each problem provides both:
- Laplace-domain transfer function (for NL-NILT via BindingModel instances)
- Spatial PDE formulation (for ETDRK via exponax stepper factories)

This enables a true head-to-head comparison on the same physical system.
"""

from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Import NL-NILT binding models (from nl-nilt-paper repo)
# ---------------------------------------------------------------------------

_NL_NILT_PATH = os.path.expanduser("~/github_repos/nl-nilt-paper")
if _NL_NILT_PATH not in sys.path:
    sys.path.insert(0, _NL_NILT_PATH)

try:
    from cadet_lab.nilt.nonlinear import LangmuirBinding, SMABinding
    HAS_NL_NILT = True
except ImportError:
    HAS_NL_NILT = False


@dataclass
class ChromatographyProblem:
    """Container for a chromatography benchmark problem.

    Dual representation:
    - `binding_model`: NL-NILT BindingModel instance (Laplace-domain)
    - `etdrk_stepper_factory`: callable(dt) -> exponax BaseStepper (time-domain)
    """
    name: str
    description: str

    # Physical parameters
    velocity: float           # Interstitial velocity [m/s]
    dispersion: float         # Axial dispersion [m^2/s]
    length: float             # Column length [m]
    col_porosity: float       # Column porosity [-]
    ka: float                 # Adsorption rate [1/s]
    kd: float                 # Desorption rate [1/s]
    qmax: float               # Maximum binding capacity [mol/m^3]

    # Simulation parameters
    t_end: float              # Simulation end time [s]
    c_feed: float             # Feed concentration [mol/m^3]

    # Nonlinearity level
    nonlinearity: str         # 'linear', 'moderate', 'strong'
    binding_type: str         # 'langmuir', 'sma'

    # Optional: particle-level parameters for GRM
    par_radius: float = 4.5e-5      # 45 um particle radius (typical HPLC)
    par_porosity: float = 0.75
    film_diffusion: float = 6.9e-6   # Film mass transfer [m/s]
    pore_diffusion: float = 7e-7     # Effective pore diffusion [m^2/s]

    # SMA-specific
    Lambda: float = 0.0
    nu: float = 0.0
    z_protein: float = 5.0
    z_salt: float = 1.0
    c_salt: float = 0.1

    # ETDRK spatial parameters
    N_spatial: int = 256
    domain_extent_factor: float = 3.0   # L_domain = factor * L_column

    def make_binding_model(self) -> object:
        """Create NL-NILT BindingModel instance."""
        if not HAS_NL_NILT:
            raise ImportError(
                "NL-NILT not available. "
                "Clone https://github.com/.../nl-nilt-paper to ~/github_repos/"
            )

        if self.binding_type == 'langmuir':
            return LangmuirBinding(
                ka=self.ka,
                kd=self.kd,
                qmax=self.qmax,
                velocity=self.velocity,
                dispersion=self.dispersion,
                length=self.length,
                col_porosity=self.col_porosity,
                par_radius=self.par_radius,
                par_porosity=self.par_porosity,
                film_diffusion=self.film_diffusion,
                pore_diffusion=self.pore_diffusion,
            )
        elif self.binding_type == 'sma':
            return SMABinding(
                ka=self.ka,
                kd=self.kd,
                Lambda=self.Lambda,
                nu=self.nu,
                z_protein=self.z_protein,
                z_salt=self.z_salt,
                c_salt=self.c_salt,
                c0=self.c_feed,
                velocity=self.velocity,
                dispersion=self.dispersion,
                length=self.length,
                col_porosity=self.col_porosity,
                par_radius=self.par_radius,
                par_porosity=self.par_porosity,
                film_diffusion=self.film_diffusion,
                pore_diffusion=self.pore_diffusion,
            )
        else:
            raise ValueError(f"Unknown binding type: {self.binding_type}")

    def make_etdrk_stepper(self, dt: float):
        """Create exponax stepper for the axial dispersion + binding PDE.

        Uses the AdvectionDiffusion stepper for the linear transport part.
        For nonlinear binding, this approximates the column as a retarded
        advection-diffusion system (linear regime) or requires a custom
        stepper (nonlinear regime).
        """
        from exponax.stepper import AdvectionDiffusion

        # Dimensionless form: X = z/L, T = t/tau
        Pe = self.velocity * self.length / self.dispersion
        tau = self.length / self.velocity

        # Map to exponax parameters on extended domain
        L_domain = self.domain_extent_factor  # dimensionless
        diffusivity = 1.0 / Pe
        velocity = 1.0

        return AdvectionDiffusion(
            num_spatial_dims=1,
            domain_extent=L_domain,
            num_points=self.N_spatial,
            dt=dt / tau,  # Convert to dimensionless time
            velocity=velocity,
            diffusivity=diffusivity,
        )

    @property
    def peclet(self) -> float:
        return self.velocity * self.length / self.dispersion

    @property
    def residence_time(self) -> float:
        return self.length / self.velocity

    @property
    def henry_constant(self) -> float:
        """Linear Henry constant.

        Langmuir: K_eq = ka * qmax / kd
        SMA: K_eq = ka/kd * (Lambda_eff)^nu where Lambda_eff = Lambda - z_salt*c_salt
        """
        if self.kd <= 0:
            return 0.0
        if self.binding_type == 'sma':
            Lambda_eff = max(self.Lambda - self.z_salt * self.c_salt, 0.0)
            return (self.ka / self.kd) * Lambda_eff ** self.nu
        return self.ka * self.qmax / self.kd


# ============================================================================
# Problem Instances
# ============================================================================

# Typical column parameters (reused)
_COL_VELOCITY = 5.75e-4   # m/s (typical analytical column)
_COL_DISPERSION = 5.75e-8 # m^2/s (Pe ~ 1000)
_COL_LENGTH = 0.014        # m (1.4 cm column)
_COL_POROSITY = 0.37

# Linear regime: Ka*c_feed << 1, so Langmuir ≈ linear
LANGMUIR_LINEAR = ChromatographyProblem(
    name="langmuir_linear",
    description="Langmuir dilute: Ka=2.69, c_feed=0.5 mM (Ka*c=0.0013)",
    velocity=_COL_VELOCITY,
    dispersion=_COL_DISPERSION,
    length=_COL_LENGTH,
    col_porosity=_COL_POROSITY,
    ka=1.144,               # 1/s
    kd=0.425,               # 1/s
    qmax=4.88,              # mM
    t_end=80.0,             # s
    c_feed=0.5e-3,          # mol/m^3 (0.5 mM, dilute)
    nonlinearity='linear',
    binding_type='langmuir',
)

# Moderate nonlinearity: visible deviation from linear breakthrough
LANGMUIR_NONLINEAR = ChromatographyProblem(
    name="langmuir_nonlinear",
    description="Langmuir moderate: Ka=2.69, c_feed=50 mM (Ka*c=0.135)",
    velocity=_COL_VELOCITY,
    dispersion=_COL_DISPERSION,
    length=_COL_LENGTH,
    col_porosity=_COL_POROSITY,
    ka=1.144,
    kd=0.425,
    qmax=4.88,
    t_end=80.0,
    c_feed=50e-3,           # 50 mM — moderate loading
    nonlinearity='moderate',
    binding_type='langmuir',
)

# Severe overloading: deep nonlinear regime with self-sharpening front
LANGMUIR_OVERLOADED = ChromatographyProblem(
    name="langmuir_overloaded",
    description="Langmuir overloaded: Ka=2.69, c_feed=500 mM (Ka*c=1.35)",
    velocity=_COL_VELOCITY,
    dispersion=_COL_DISPERSION,
    length=_COL_LENGTH,
    col_porosity=_COL_POROSITY,
    ka=1.144,
    kd=0.425,
    qmax=4.88,
    t_end=80.0,
    c_feed=500e-3,          # 500 mM — severe overloading
    nonlinearity='strong',
    binding_type='langmuir',
)

# Ion-exchange chromatography (SMA) — numerically tractable parameters
# The GRM transfer function uses cmath.sinh(xi) where xi = r_p * sqrt(s*beta/D_p).
# For SMA with large K_eq, beta can be huge. We need large D_p and small r_p
# to keep xi bounded.
SMA_PROTEIN = ChromatographyProblem(
    name="sma_protein",
    description="SMA ion exchange: lysozyme at high salt (weak binding)",
    velocity=_COL_VELOCITY,
    dispersion=_COL_DISPERSION,
    length=_COL_LENGTH,
    col_porosity=_COL_POROSITY,
    ka=10.0,                 # 1/s
    kd=500.0,                # 1/s (very fast desorption)
    qmax=0.0,                # SMA uses Lambda instead
    Lambda=50.0,             # mM ionic capacity (small)
    nu=1.5,                  # characteristic charge (low -> weak binding)
    z_protein=2.0,
    z_salt=1.0,
    c_salt=40.0,             # mM salt
    t_end=120.0,
    c_feed=0.1,              # 0.1 mM protein
    nonlinearity='moderate',
    binding_type='sma',
    par_radius=2.25e-5,      # 22.5 um radius (smaller particles)
    par_porosity=0.75,
    film_diffusion=6.9e-6,
    pore_diffusion=7e-6,     # 10x larger pore diffusion
)


def get_chromatography_problems() -> dict[str, ChromatographyProblem]:
    """Get all chromatography benchmark problems."""
    return {
        "langmuir_linear": LANGMUIR_LINEAR,
        "langmuir_nonlinear": LANGMUIR_NONLINEAR,
        "langmuir_overloaded": LANGMUIR_OVERLOADED,
        "sma_protein": SMA_PROTEIN,
    }
