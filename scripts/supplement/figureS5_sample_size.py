"""Reproduce Figure S5: Effect of labeled sample size on detection performance."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import FIG_OUT_DIR, TABLE_DATA_DIR
from lar.plots.style import setup_style
from lar.plots.summary import sample_size


def main() -> None:
    setup_style()
    sample_size(TABLE_DATA_DIR, FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'figure_sample_size.pdf'}")


if __name__ == "__main__":
    main()
