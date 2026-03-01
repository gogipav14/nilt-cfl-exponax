"""
Master reproduction script for the CFL-ETDRK extension paper.

Reproduces all tables, figures, and numerical results from the manuscript.

Usage:
    python3 reproduce_paper.py --all          # Run everything
    python3 reproduce_paper.py --linear       # Table 1: Linear head-to-head
    python3 reproduce_paper.py --nonlinear    # Table 2: CFL-tuned vs manual dt
    python3 reproduce_paper.py --thermal      # Thermodynamic floor demo
    python3 reproduce_paper.py --chromat      # Table 3: NL-NILT vs ETDRK
    python3 reproduce_paper.py --figures      # Generate all PDF figures
"""

import argparse
import sys
import os

# Add paths
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.expanduser("~/exponax"))
sys.path.insert(0, os.path.expanduser("~/nilt-cfl"))
sys.path.insert(0, os.path.expanduser("~/github_repos/nl-nilt-paper"))


def run_linear():
    """Table 1: Linear head-to-head (NILT-CFL vs ETDRK)."""
    print("\n" + "=" * 70)
    print("TABLE 1: Linear Head-to-Head (NILT-CFL vs ETDRK)")
    print("=" * 70)
    from benchmarks.linear_comparison import run_all_linear_benchmarks
    run_all_linear_benchmarks()


def run_nonlinear():
    """Table 2: CFL-tuned vs manual dt (Burgers, KS)."""
    print("\n" + "=" * 70)
    print("TABLE 2: Nonlinear CFL-Tuned vs Manual dt")
    print("=" * 70)
    from benchmarks.nonlinear_cfl import run_all_nonlinear_benchmarks
    run_all_nonlinear_benchmarks()


def run_thermal():
    """Thermodynamic floor demonstration (Section 6.3)."""
    print("\n" + "=" * 70)
    print("SECTION 6.3: Thermodynamic Floor Demonstration")
    print("=" * 70)
    from benchmarks.thermodynamic_limit import run_thermodynamic_demonstration
    run_thermodynamic_demonstration()


def run_chromatography():
    """Table 3: NL-NILT vs ETDRK chromatography comparison."""
    print("\n" + "=" * 70)
    print("TABLE 3: NL-NILT vs ETDRK Chromatography Comparison")
    print("=" * 70)
    from benchmarks.nl_nilt_comparison import run_nl_nilt_benchmark
    run_nl_nilt_benchmark()


def run_figures():
    """Generate all PDF figures for the paper."""
    print("\n" + "=" * 70)
    print("GENERATING PAPER FIGURES")
    print("=" * 70)
    from benchmarks.generate_figures import (
        figure_thermal_decay,
        figure_precision_comparison,
        figure_feasibility_region,
        figure_linear_comparison,
        figure_nonlinear_accuracy,
    )
    print("\n[1/5] Thermal decay (Fig. 1)...")
    figure_thermal_decay()
    print("[2/5] Precision comparison (Fig. 2)...")
    figure_precision_comparison()
    print("[3/5] Feasibility region (Fig. 3)...")
    figure_feasibility_region()
    print("[4/5] Linear comparison (Fig. 4)...")
    figure_linear_comparison()
    print("[5/5] Nonlinear accuracy (Fig. 5)...")
    figure_nonlinear_accuracy()


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all results for the CFL-ETDRK paper."
    )
    parser.add_argument("--all", action="store_true", help="Run everything")
    parser.add_argument("--linear", action="store_true", help="Table 1")
    parser.add_argument("--nonlinear", action="store_true", help="Table 2")
    parser.add_argument("--thermal", action="store_true", help="Thermodynamic demo")
    parser.add_argument("--chromat", action="store_true", help="Table 3")
    parser.add_argument("--figures", action="store_true", help="Generate PDF figures")

    args = parser.parse_args()

    if not any([args.all, args.linear, args.nonlinear, args.thermal,
                args.chromat, args.figures]):
        args.all = True

    if args.all or args.linear:
        run_linear()
    if args.all or args.nonlinear:
        run_nonlinear()
    if args.all or args.thermal:
        run_thermal()
    if args.all or args.chromat:
        run_chromatography()
    if args.all or args.figures:
        run_figures()

    print("\n" + "=" * 70)
    print("REPRODUCTION COMPLETE")
    print("=" * 70)
    print("Figures saved to: paper/figures/")
    print("To compile the paper: cd paper && make")


if __name__ == "__main__":
    main()
