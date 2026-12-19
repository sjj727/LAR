"""Reproduce Table S10: Non-temporal pretraining MIA on MIMIR across five Pile domains."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import RESULTS_DIR, TABLE_OUT_DIR
from lar.io_utils import load_json, print_table, save_table

DOMAINS = ["wikipedia_(en)", "arxiv", "pubmed_central", "github", "pile_cc"]
BASE_METHODS = [
    ("Loss", "Loss"),
    ("Zlib", "Zlib"),
    ("Min-K%", "MinK_20"),
    ("Min-K%++", "MinKpp_20"),
    ("Ref", "Ref"),
    ("ReCaLL", "ReCaLL"),
    ("Lowercase", "Lowercase"),
    ("PAC", "PAC"),
    ("DC-PDD", "DC_PDD"),
]


def main() -> None:
    boot = load_json(RESULTS_DIR / "all_tables_bootstrap_ci.json")["tableS10_mimir"]
    models = [
        ("Pythia-1B", "pythia-1b"),
        ("Pythia-6.9B", "pythia-6.9b"),
        ("Pythia-12B", "pythia-12b"),
    ]
    headers = ["Model", "Method", "Wikipedia", "arXiv", "PubMed", "GitHub", "Pile-CC", "Mean"]
    rows = []
    for m_name, m_key in models:
        dm = boot[m_key]
        for label, key in BASE_METHODS + [("LAR-1", "LAR-1"), ("LAR-2", "LAR-2")]:
            cols = [
                f"{dm['domains'][dom]['methods'][key]['auc']:.3f} ({dm['domains'][dom]['methods'][key]['se']:.3f})"
                for dom in DOMAINS
            ]
            mean_r = dm["mean"][key]
            rows.append([m_name, label] + cols + [f"{mean_r['auc']:.3f} ({mean_r['se']:.3f})"])
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS10_mimir.csv")


if __name__ == "__main__":
    main()
