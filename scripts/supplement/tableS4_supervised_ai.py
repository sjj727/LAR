"""Reproduce Table S4: AI-generated text detection AUC under common supervision."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import TABLE_DATA_DIR, TABLE_OUT_DIR
from lar.io_utils import load_csv, print_table, save_table


def main() -> None:
    rows = load_csv(TABLE_DATA_DIR / "tableS4_supervised_ai.csv")
    headers = ["Method", "DeepSeek-7B", "OLMo-7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
    out = [
        [r["method"], r["deepseek_7b"], r["olmo_7b"], r["qwen3_4b"], r["qwen3_8b"], r["qwen3_14b"]]
        for r in rows
    ]
    print_table(headers, out)
    save_table(out, headers, TABLE_OUT_DIR / "tableS4_supervised_ai.csv")


if __name__ == "__main__":
    main()
