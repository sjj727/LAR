"""Reproduce Table S3: WikiMIA AUC under common supervision."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    rows = load_csv(TABLE_DATA_DIR / "tableS3_supervised_wiki.csv")
    headers = ["Method", "Pythia-1B", "Pythia-6.9B", "Pythia-12B", "LLaMA-2-7B", "Falcon-7B"]
    out = [
        [r["method"], r["pythia_1b"], r["pythia_6p9b"], r["pythia_12b"], r["llama2_7b"], r["falcon_7b"]]
        for r in rows
    ]
    print_table(headers, out)
    save_table(out, headers, TABLE_OUT_DIR / "tableS3_supervised_wiki.csv")


if __name__ == "__main__":
    main()
