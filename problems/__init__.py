"""
Benchmark problem suite for CFL-informed ETDRK paper.

Problems organized by type:
- linear: Diffusion, Advection-Diffusion (shared with NILT-CFL)
- nonlinear: Burgers, KdV, Kuramoto-Sivashinsky
- reaction: Fisher-KPP, Allen-Cahn, Gray-Scott
- chromatography: Langmuir, SMA (NL-NILT vs ETDRK comparison)
"""

from .linear import DIFFUSION_1D, ADVECTION_DIFFUSION_1D, get_linear_problems
from .nonlinear import BURGERS_1D, KDV_1D, KS_1D, get_nonlinear_problems
from .reaction import FISHER_KPP_1D, ALLEN_CAHN_1D, GRAY_SCOTT_1D, get_reaction_problems
from .chromatography import (
    LANGMUIR_LINEAR, LANGMUIR_NONLINEAR, LANGMUIR_OVERLOADED, SMA_PROTEIN,
    get_chromatography_problems,
)
