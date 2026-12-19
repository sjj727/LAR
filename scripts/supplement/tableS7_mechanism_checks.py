"""Reproduce Table S7: Values underlying the restricted channel and array analyses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    state_rows = load_csv(TABLE_DATA_DIR / "state_restrictions.csv")
    array_rows = load_csv(TABLE_DATA_DIR / "array_restrictions.csv")

    rows = []
    for spec, label in [
        ("raw", "Raw log probability"),
        ("raw_bos", "+ BOS-relative probability"),
        ("standardized", "+ Vocabulary-standardized channels"),
        ("calibrated", "+ Local context response"),
    ]:
        w = next(float(r["auc"]) for r in state_rows if r["task"] == "wikimia" and r["order"] == "second" and r["variant"] == spec)
        a = next(float(r["auc"]) for r in state_rows if r["task"] == "aidetect" and r["order"] == "second" and r["variant"] == spec)
        rows.append(["Channels (LAR-2)", label, f"{w:.3f}", f"{a:.3f}"])

    for order, o_lbl in [("first", "LAR-1"), ("second", "LAR-2")]:
        for res, r_lbl in [("boundary", "Full-context cells"), ("interior", "Shorter-context cells"), ("complete", "Complete array")]:
            w = next(float(r["auc"]) for r in array_rows if r["task"] == "wikimia" and r["order"] == order and r["restriction"] == res)
            a = next(float(r["auc"]) for r in array_rows if r["task"] == "aidetect" and r["order"] == order and r["restriction"] == res)
            rows.append([f"Array ({o_lbl})", r_lbl, f"{w:.3f}", f"{a:.3f}"])

    headers = ["Component", "Restriction", "WikiMIA", "AI detection"]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS7_mechanism_checks.csv")


if __name__ == "__main__":
    main()
