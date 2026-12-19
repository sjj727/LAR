"""Reproduce Figure 1: Sources of detection information in the likelihood array."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import FIG_OUT_DIR, TABLE_DATA_DIR
from lar.plots.mechanism import plot_mechanism


def main() -> None:
    plot_mechanism(TABLE_DATA_DIR, FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'figure_mechanism.pdf'}")


if __name__ == "__main__":
    main()
