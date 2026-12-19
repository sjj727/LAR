"""Reproduce Table S14: Controlled squared-projection simulation vs. unrestricted fit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_OUT_DIR
from lar.io_utils import print_table, save_table
from lar.spectra import run_projection_simulation


def main() -> None:
    res = run_projection_simulation(n_rep=15)
    headers = ["Model", "MSE", "SE", "Excess over unrestricted"]
    rows = [["Unrestricted (465)", f"{res['full_mean']:.4f}", f"{res['full_se']:.4f}", "0.0000"]]
    for R, m, se, ex in zip(res["R_grid"], res["proj_mean"], res["proj_se"], res["excess"]):
        rows.append([f"R={int(R)}", f"{m:.4f}", f"{se:.4f}", f"{ex:+.4f}"])
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS14_rate_simulation.csv")


if __name__ == "__main__":
    main()
