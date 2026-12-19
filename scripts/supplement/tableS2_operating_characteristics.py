"""Reproduce Table S2: Low-FPR operating characteristics of LAR-2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lar.config import RESULTS_DIR, TABLE_OUT_DIR
from lar.io_utils import load_json, print_table, save_table

ROWS = [
    ("WikiMIA", "Pythia-1B", "wiki_pythia1b"),
    ("WikiMIA", "Pythia-6.9B", "wiki_pythia6p9b"),
    ("WikiMIA", "Pythia-12B", "wiki_pythia12b"),
    ("WikiMIA", "LLaMA-2-7B", "wiki_llama2_7b"),
    ("WikiMIA", "Falcon-7B", "wiki_falcon7b"),
    ("AI detection", "DeepSeek-7B", "ai_deepseek7b"),
    ("AI detection", "OLMo-7B", "ai_olmo7b"),
    ("AI detection", "Qwen3-4B", "ai_qwen4b"),
    ("AI detection", "Qwen3-8B", "ai_qwen8b"),
    ("AI detection", "Qwen3-14B", "ai_qwen14b"),
]


def main() -> None:
    boot = load_json(RESULTS_DIR / "local_tables_bootstrap_ci.json")["tableS2"]
    headers = ["Task", "Model", "pAUC_0.10", "TPR_0.01", "TPR_0.05", "TPR_0.10"]
    out = [
        [
            task,
            model,
            f"{boot[key]['pauc']['val']:.3f} ({boot[key]['pauc']['se']:.3f})",
            f"{boot[key]['tpr_0.01']['val']:.3f} ({boot[key]['tpr_0.01']['se']:.3f})",
            f"{boot[key]['tpr_0.05']['val']:.3f} ({boot[key]['tpr_0.05']['se']:.3f})",
            f"{boot[key]['tpr_0.10']['val']:.3f} ({boot[key]['tpr_0.10']['se']:.3f})",
        ]
        for task, model, key in ROWS
    ]
    print_table(headers, out)
    save_table(out, headers, TABLE_OUT_DIR / "tableS2_operating.csv")


if __name__ == "__main__":
    main()
