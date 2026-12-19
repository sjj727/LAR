"""Reproduce Table S9: Within-group and out-of-group AUCs for LAR-2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    raw = load_csv(TABLE_DATA_DIR / "transfer_results.csv")
    rows = [
        [r["task"], r["analysis"], r["test_group"], r["n_test"], f"{float(r['auc']):.3f}"]
        for r in raw
        if r.get("order", "second") == "second"
    ]
    headers = ["Task", "Analysis", "Test group", "Test size", "AUC"]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS9_transfer.csv")


if __name__ == "__main__":
    main()
