"""Paths and settings for the final solution."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "assignment-data-mining-261.zip"
SCORE_CACHE = ROOT / "data" / "phase_c_scores.npz"


@dataclass(frozen=True)
class StackSettings:
    keep_fraction: float
    ridge_penalty: float
    anchor_weight: float
    max_cpu_weight: float
    family_size_power: float
    calibration_folds: int
    full_fit_weight: float


with (ROOT / "solution.toml").open("rb") as file:
    _settings = tomllib.load(file)

STACK = StackSettings(**_settings["stack"])
ANCHOR_RIDGE_PENALTY = _settings["anchor"]["ridge_penalty"]
ARCHIVE_SHA256 = _settings["reference"]["archive_sha256"]
SUBMISSION_SHA256 = _settings["reference"]["submission_sha256"]
