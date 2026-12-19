"""Reproduce Table S1: Primary numerical specification and optimization settings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import FIXED, TABLE_OUT_DIR
from lar.io_utils import print_table, save_table


def main() -> None:
    d_h = 1 + 5 + FIXED.state_frequencies
    d = FIXED.r_basis * d_h
    rows = [
        ["Context-scale grid", "G=24 evenly spaced nodes on [0, 1]"],
        ["Context & position bases", f"Piecewise-linear hat bases: d_u={FIXED.r_basis}, d_v={FIXED.u_basis}"],
        ["Channel basis", f"d_h={d_h} (1 + 5 channels + {FIXED.state_frequencies} RFF, bandwidths={FIXED.bandwidths}, seed={FIXED.seed})"],
        ["Path / LAR-1 dimension", f"d={d}, LAR-1={FIXED.u_basis * d}"],
        ["Squared projections (LAR-2)", f"R={FIXED.quadratic_rank} spherical directions (d_v*R={FIXED.u_basis * FIXED.quadratic_rank})"],
        ["Ridge optimization", f"lambda={FIXED.l2}, balanced={FIXED.balance_classes}, L-BFGS (tol=1e-5, max_iter=600)"],
    ]
    headers = ["Component", "Specification"]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS1_settings.csv")


if __name__ == "__main__":
    main()
