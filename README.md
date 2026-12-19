# Token-Level Likelihood-Array Regression (LAR)

Code and reproduction scripts for *Token-Level Likelihood-Array Regression for Membership Inference and AI-Generated Text Detection*.

## Setup

Python 3.10+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To extract new likelihood arrays from HuggingFace causal language models (optional, GPU recommended), also install `torch` and `transformers`.

## Repository layout

```text
lar/
  config.py          Default grid, basis, projection, and ridge settings
  data.py            Array I/O and context-scale alignment
  extract.py         Full O(T^2) and subsampled O(T)-cell likelihood-array extraction
  model.py           Channel maps, path aggregation, and ridge logistic regression
  evaluation.py      Stratified/paired folds and ROC/AUC metrics
  spectra.py         Empirical spectral diagnostics and controlled rate simulations
  io_utils.py        Table printing and CSV/JSON helpers
  plots/             Publication plotting utilities
scripts/
  main/              Standalone scripts for every main-paper table and figure
  supplement/        Standalone scripts for every supplementary table and figure
  extract_arrays.py  CLI for extracting aligned arrays from raw JSONL texts
  run_all.py         Run all main and supplementary scripts in sequence
data/
  results/           Saved evaluation summaries, surfaces, and tables
  metadata/          Dataset split metadata
outputs/
  figures/           Generated PDF/PNG figures
  tables/            Generated CSV tables
```

## Reproducing main-paper tables and figures

Run all scripts at once with `python scripts/run_all.py`, or run any item individually:

| Manuscript item | Description | Command |
| --- | --- | --- |
| Table 1 | WikiMIA membership inference (5 models) | `python scripts/main/table1_wikimia.py` |
| Table 2 | AI-generated text detection (5 models) | `python scripts/main/table2_aidetect.py` |
| Figure 1 | Sources of detection information (channel and array restrictions) | `python scripts/main/figure1_mechanism.py` |
| Figure 2 | Estimated LAR-1 coefficient contrasts (3 channels) | `python scripts/main/figure2_contrasts.py` |
| Table 3 | Controlled verified fine-tuning MIA (`E=0,1,2,3`) | `python scripts/main/table3_verified_mia.py` |
| Table 4 | Robustness to sentence-level editing (sentence replacement) | `python scripts/main/table4_edited_ai.py` |

## Reproducing supplementary tables and figures

| Supplement item | Description | Command |
| --- | --- | --- |
| Table S1 | Numerical specification and optimization settings | `python scripts/supplement/tableS1_settings.py` |
| Table S2 | Low-FPR operating characteristics of LAR-2 | `python scripts/supplement/tableS2_operating_characteristics.py` |
| Table S3 | WikiMIA under common supervision | `python scripts/supplement/tableS3_supervised_wiki.py` |
| Table S4 | AI-generated text detection under common supervision | `python scripts/supplement/tableS4_supervised_ai.py` |
| Table S5 | Additional generator: Claude-3.5-Haiku | `python scripts/supplement/tableS5_claude_generator.py` |
| Table S6 | Additional generator: Gemini-2.5-Flash | `python scripts/supplement/tableS6_gemini_generator.py` |
| Figure S1 | Estimated coefficient contrasts for all five channels | `python scripts/supplement/figureS1_contrasts_all.py` |
| Table S7 | Values underlying restricted channel and array analyses | `python scripts/supplement/tableS7_mechanism_checks.py` |
| Table S8 | Median test AUC by labeled sample size | `python scripts/supplement/tableS8_sample_size.py` |
| Figure S2 | Sensitivity to numerical specification and random seeds | `python scripts/supplement/figureS2_stability.py` |
| Figure S3 | Simulation study | `python scripts/supplement/figureS3_simulation.py` |
| Figure S4 | Transfer across text length groups and domains | `python scripts/supplement/figureS4_transfer.py` |
| Table S9 | Within-group and out-of-group transfer AUCs | `python scripts/supplement/tableS9_transfer.py` |
| Figure S5 | Effect of labeled sample size | `python scripts/supplement/figureS5_sample_size.py` |
| Table S10 | Non-temporal pretraining MIA on MIMIR (5 Pile domains) | `python scripts/supplement/tableS10_mimir.py` |
| Table S11 | Long-text MIA on BookMIA (`T=512`) | `python scripts/supplement/tableS11_bookmia.py` |
| Table S12 | Per-document GPU latency and peak VRAM (`T=128..2048`) | `python scripts/supplement/tableS12_runtime.py` |
| Table S13 | Empirical covariance spectra and OOF predictor kurtosis | `python scripts/supplement/tableS13_spectra.py` |
| Figure S6 | Empirical covariance spectra vs. product-spectrum envelope | `python scripts/supplement/figureS6_spectra.py` |
| Table S14 | Controlled squared-projection simulation vs. unrestricted fit | `python scripts/supplement/tableS14_rate_simulation.py` |
| Figure S7 | Controlled spectral-rate and squared-projection simulation | `python scripts/supplement/figureS7_rate_simulation.py` |

Note: `figureS6_spectra.py` computes exact empirical covariance spectra from aligned `.npz` caches placed in `data/aligned/` (omitted from git due to file size, or regenerated via `scripts/extract_arrays.py`). `tableS14_rate_simulation.py` and `figureS7_rate_simulation.py` run the controlled simulations directly on CPU (~15 seconds).

## Extracting likelihood arrays from raw texts

Given a JSONL file with fields `text`, `label`, and optional `uid`:

```bash
python scripts/extract_arrays.py \
  --model EleutherAI/pythia-1b \
  --input texts.jsonl \
  --output data/aligned/custom_arrays.npz
```

Array extraction uses the subsampled $O(T)$-cell anchored construction by default (`--anchors 4`). Pass `--exact` to evaluate all $O(T^2)$ prefix starts.
