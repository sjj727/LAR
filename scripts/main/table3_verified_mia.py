"""Reproduce Table 3: Controlled verified fine-tuning membership inference on Pythia-1B."""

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
    boot = load_json(RESULTS_DIR / "all_tables_bootstrap_ci.json")["table3_verified_mia"]
    epochs = ["E=0", "E=1", "E=2", "E=3"]
    key_map = {
        "Loss": "Loss",
        "Zlib": "Zlib",
        "Min-K%": "MinK_20",
        "Min-K%++": "MinKpp_20",
        "Ref": "Ref",
        "ReCaLL": "ReCaLL",
        "Lowercase": "Lowercase",
        "PAC": "PAC",
        "DC-PDD": "DC_PDD",
        "LAR-1": "LAR-1",
        "LAR-2": "LAR-2",
    }
    headers = ["Method", "E=0 (null)", "E=1", "E=2", "E=3"]
    rows = [
        [label]
        + [f"{boot[e]['methods'][key_map[label]]['auc']:.3f} ({boot[e]['methods'][key_map[label]]['se']:.3f})" for e in epochs]
        for label, _ in METHODS
    ]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "table3_verified_mia.csv")


if __name__ == "__main__":
    main()
