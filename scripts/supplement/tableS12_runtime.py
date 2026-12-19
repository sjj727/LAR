"""Reproduce Table S12: Per-document GPU latency and peak VRAM across T=128..2048."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import RESULTS_DIR, TABLE_OUT_DIR
from lar.io_utils import load_json, print_table, save_table


def _fmt(entry: dict) -> str:
    return f"{entry['median_s']:.3f}s / {entry['peak_vram_gb']:.2f}GB"


def main() -> None:
    root = RESULTS_DIR / "long_texts"
    lengths = [128, 512, 1024, 2048]
    headers = ["Model", "Configuration", "T=128", "T=512", "T=1024", "T=2048"]
    rows = []
    for m_label, fname in [("Pythia-1B", "runtime_vram_zerodrop_pythia-1b.json"), ("Qwen3-4B", "runtime_vram_zerodrop_Qwen3-4B.json")]:
        lookup = {(int(r["T"]), r["config"]): r for r in load_json(root / fname)}
        for cfg_label, key in [("Full-context only", "full_only"), ("LAR (4 anchors)", "zerodrop_S4"), ("LAR (8 anchors)", "zerodrop_S8")]:
            rows.append([m_label, cfg_label] + [_fmt(lookup[(t, key)]) for t in lengths])
    print_table(headers, rows)
    save_table(rows, headers, TABLE_OUT_DIR / "tableS12_runtime.csv")


if __name__ == "__main__":
    main()
