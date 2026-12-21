"""Absolute project paths (built from this file, so scripts work from any working directory)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # 04_phish_or_legit/
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
CONFIGS = ROOT / "configs"
ARTIFACTS = ROOT / "artifacts"
MODELS = ARTIFACTS / "models"
VECTORIZERS = ARTIFACTS / "vectorizers"
TOKENIZERS = ARTIFACTS / "tokenizers"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"

CORPUS_CSV = PROCESSED / "corpus.csv"            # canonical main corpus (with split column)
EXTERNAL_CSV = PROCESSED / "external_test.csv"   # independent external test set
ROBUSTNESS_CSV = PROCESSED / "robustness.csv"    # synthetic robustness sets (never used for training)


def load_config(name: str = "experiment.json") -> dict:
    return json.loads((CONFIGS / name).read_text())


for _p in (INTERIM, PROCESSED, EXTERNAL / "raw", MODELS, VECTORIZERS, TOKENIZERS, FIGURES, METRICS):
    _p.mkdir(parents=True, exist_ok=True)
