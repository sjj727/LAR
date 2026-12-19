"""Reproduce Figure S3: Simulation study comparing LAR-1, LAR-2, and restricted models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import FIG_OUT_DIR, TABLE_DATA_DIR
from lar.plots.style import setup_style
from lar.plots.summary import simulation


def main() -> None:
    setup_style()
    simulation(TABLE_DATA_DIR, FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'figure_simulation.pdf'}")


if __name__ == "__main__":
    main()
