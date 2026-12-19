"""Reproduce Figure 2: Estimated LAR-1 coefficient contrasts for three channels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from lar.config import FIG_OUT_DIR, SURFACE_DIR
from lar.plots.contrasts import TASKS, render_contrast_figure
from lar.plots.style import setup_style


def main() -> None:
    setup_style()
    surfaces = {k: dict(np.load(SURFACE_DIR / f"{k}_functional_surfaces.npz")) for k, _ in TASKS}
    render_contrast_figure(surfaces, (0, 2, 3), "figure_functional_contrasts", FIG_OUT_DIR)
    print(f"Saved {FIG_OUT_DIR / 'figure_functional_contrasts.pdf'}")


if __name__ == "__main__":
    main()
