"""Reproduce Table 4: Robustness to sentence-level human-edited AI text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import RESULTS_DIR, TABLE_OUT_DIR
from lar.io_utils import load_json, print_table, save_table

MODELS = [
    "DeepSeek-R1-Distill-Qwen-7B",
    "OLMo-2-1124-7B",
    "Qwen3-4B",
    "Qwen3-8B",
    "Qwen3-14B",
]
METHODS = [
    ("Likelihood", "likelihood", False),
    ("Entropy", "entropy", True),
    ("Rank", "rank", False),
    ("Log-rank", "log_rank", False),
    ("LRR", "lrr", False),
    ("Fast-DetectGPT", "fast_detectgpt", False),
    ("RADAR", "RADAR", False),
    ("LAR-1", "Sparse_LAR1_ZeroShot", False),
    ("LAR-2", "Sparse_LAR2_ZeroShot", False),
]
LEVELS = [("orig", "0%"), ("edit_15", "15%"), ("edit_30", "30%"), ("edit_50", "50%")]


def main() -> None:
    boot = load_json(RESULTS_DIR / "all_tables_bootstrap_ci.json")["table4_edited_ai"]
    key_map = {
        "Likelihood": "likelihood",
        "Entropy": "entropy",
        "Rank": "rank",
        "Log-rank": "log_rank",
        "LRR": "lrr",
        "Fast-DetectGPT": "fast_detectgpt",
        "RADAR": "RADAR",
        "LAR-1": "LAR-1",
        "LAR-2": "LAR-2",
    }
    headers = ["Method"] + [lbl for _, lbl in LEVELS]
    rows = [
        [name]
        + [f"{boot[lvl]['methods'][key_map[name]]['auc']:.3f} ({boot[lvl]['methods'][key_map[name]]['se']:.3f})" for lvl, _ in LEVELS]
        for name, _, _ in METHODS
    ]
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "table4_edited_ai.csv")


if __name__ == "__main__":
    main()
