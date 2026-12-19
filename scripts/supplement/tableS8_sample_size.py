"""Reproduce Table S8: Median test AUC by labeled sample size."""

import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    raw = load_csv(TABLE_DATA_DIR / "sample_size_results.csv")
    buckets = defaultdict(list)
    for r in raw:
        key = (r["task"], int(r["n_labeled"]), r["method"])
        buckets[key].append(float(r["auc"]))

    rows = []
    for task, sizes in [("wikimia", [100, 200, 400, 800, 1237]), ("aidetect", [100, 200, 400, 800, 960])]:
        for n in sizes:
            vals = []
            for var in ("boundary", "first", "second"):
                arr = buckets[(task, n, var)]
                vals.append(f"{np.median(arr):.3f}" if arr else "-")
            rows.append([task, str(n)] + vals)

    headers = ["Task", "Train n", "Full-context", "LAR-1", "LAR-2"]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS8_sample_size.csv")


if __name__ == "__main__":
    main()
