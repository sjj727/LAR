"""Reproduce Table S11: Long-text membership inference on BookMIA (T=512)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import RESULTS_DIR, TABLE_OUT_DIR
from lar.io_utils import load_json, print_table, save_table

METHODS = [
    ("Loss", "Loss"),
    ("Zlib", "Zlib"),
    ("Min-K%", "MinK_20"),
    ("Min-K%++", "MinKpp_20"),
    ("Ref", "Ref"),
    ("ReCaLL", "ReCaLL"),
    ("Lowercase", "Lowercase"),
    ("PAC", "PAC"),
    ("DC-PDD", "DC_PDD"),
    ("LAR-1", "LAR_1_l2=0.01"),
    ("LAR-2", "LAR_2_l2=0.01"),
]


def main() -> None:
    boot = load_json(RESULTS_DIR / "all_tables_bootstrap_ci.json")["tableS11_bookmia"]
    key_map = {lbl: ("LAR-1" if lbl == "LAR-1" else "LAR-2" if lbl == "LAR-2" else k) for lbl, k in METHODS}
    models = ["pythia-1b", "pythia-6.9b", "pythia-12b"]
    headers = ["Method", "Pythia-1B", "Pythia-6.9B", "Pythia-12B"]
    rows = [
        [lbl]
        + [f"{boot[m]['methods'][key_map[lbl]]['auc']:.3f} ({boot[m]['methods'][key_map[lbl]]['se']:.3f})" for m in models]
        for lbl, _ in METHODS
    ]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS11_bookmia.csv")


if __name__ == "__main__":
    main()
