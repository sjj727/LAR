"""Reproduce Table S13: Empirical covariance spectra and OOF predictor kurtosis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    rows = load_csv(TABLE_DATA_DIR / "tableS13_spectra.csv")
    headers = ["Dataset", "Model", "nu_path", "nu_phi1", "nu_phi2", "nu_prod", "C_gamma", "OOF kurtosis"]
    out = [
        [r["dataset"], r["model"], r["nu_path"], r["nu_phi1"], r["nu_phi2"], r["nu_prod"], r["C_gamma"], r["oof_kurtosis"]]
        for r in rows
    ]
    print_table(headers, out)
    save_table(out, headers, TABLE_OUT_DIR / "tableS13_spectra.csv")


if __name__ == "__main__":
    main()
