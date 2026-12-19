"""Default configuration and paths for likelihood-array regression."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
TABLE_DATA_DIR = RESULTS_DIR / "tables"
SURFACE_DIR = RESULTS_DIR / "functional_interpretability"
OUTPUT_DIR = ROOT / "outputs"
FIG_OUT_DIR = OUTPUT_DIR / "figures"
TABLE_OUT_DIR = OUTPUT_DIR / "tables"


@dataclass(frozen=True)
class DataSpec:
    key: str
    task: str
    model: str

    @property
    def cache(self) -> Path:
        return DATA_DIR / "aligned" / f"{self.key}_r24_exact_targets_v3.npz"

    @property
    def metadata(self) -> Path:
        return DATA_DIR / "metadata" / f"{self.key}.csv"


DATA_SPECS = (
    DataSpec("wiki_pythia1b", "wikimia", "Pythia-1B"),
    DataSpec("ai_deepseek7b", "aidetect", "DeepSeek-7B"),
)
SPEC_BY_KEY = {spec.key: spec for spec in DATA_SPECS}


@dataclass(frozen=True)
class SieveConfig:
    r_basis: int = 12
    u_basis: int = 6
    state_frequencies: int = 96
    quadratic_rank: int = 1024
    l2: float = 0.01
    bandwidths: tuple[float, ...] = (0.5, 1.0, 2.0)
    state_spec: str = "calibrated"
    seed: int = 0
    standardize_paths: bool = True
    balance_classes: bool = True
    quadratic_mode: str = "complete"
    n_anchors: int = 4
    local_lags: tuple[int, ...] = (1, 2, 4, 8)


FIXED = SieveConfig()
STATE_NAMES = (
    "Log probability",
    "Context contrast",
    "Standardized likelihood",
    "Standardized contrast",
    "Local slope",
)
