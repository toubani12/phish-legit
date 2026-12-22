import json

import numpy as np
import pandas as pd
import pytest

from src.models.registry import MODEL_NAMES, fit_model, load_model
from src.paths import ARTIFACTS, CORPUS_CSV, METRICS

ARTIFACTS_READY = (ARTIFACTS / "thresholds.json").exists()
TEXTS = ["URGENT! You have won a £900 prize. Call 09061702894 to claim now",
         "ok see you at home later", "Your account is locked, verify at secure-login.xyz", ""]


@pytest.mark.skipif(not ARTIFACTS_READY, reason="run python -m src.training.final first")
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_model_loads_and_predicts(name):
    m = load_model(name, ARTIFACTS)
    p = m.predict_proba(TEXTS)
    assert p.shape == (len(TEXTS),) and np.all((p >= 0) & (p <= 1))
    assert np.allclose(p, load_model(name, ARTIFACTS).predict_proba(TEXTS))       # reload -> same outputs
    assert p[0] > p[1]                                                             # obvious scam > chat


@pytest.mark.skipif(not ARTIFACTS_READY or not (METRICS / "predictions.csv.gz").exists(), reason="no predictions")
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_model_reproduces_logged_test_predictions(name):
    preds = pd.read_csv(METRICS / "predictions.csv.gz")
    d = preds[(preds.model == name) & (preds.variant == "optimized") & (preds.seed == 0) & (preds.set == "test")]
    corpus = pd.read_csv(CORPUS_CSV).set_index("id")
    p = load_model(name, ARTIFACTS).predict_proba(corpus.loc[d.id, "text"])
    assert np.allclose(p, d.p.values, atol=1e-5)


@pytest.mark.skipif(not ARTIFACTS_READY, reason="no thresholds")
def test_thresholds_and_manifest():
    thr = json.loads((ARTIFACTS / "thresholds.json").read_text())
    assert set(thr) == set(MODEL_NAMES) and all(0 < v["val_f1_optimal"] < 1 for v in thr.values())
    man = json.loads((ARTIFACTS / "manifest.json").read_text())
    assert {"environment", "seeds", "data", "configs"} <= set(man)


@pytest.mark.skipif(not CORPUS_CSV.exists(), reason="no data")
@pytest.mark.parametrize("name,cfg", [
    ("logreg", {"features": "word12", "C": 1.0}),
    ("lstm", {"emb_dim": 16, "hidden": 16, "dropout": 0.2, "lr": 3e-3, "batch_size": 32, "max_len": 32, "max_epochs": 2}),
])
def test_training_is_reproducible(name, cfg):
    c = pd.read_csv(CORPUS_CSV)
    b = c[c.label.notna()]
    tr = b[b.split == "train"].groupby("label").head(150)
    va = b[b.split == "val"].groupby("label").head(40)
    runs = [fit_model(name, tr.text, tr.label.values, cfg, val_texts=va.text, val_y=va.label.values, seed=3)
            .predict_proba(va.text) for _ in range(2)]
    assert np.array_equal(runs[0], runs[1])
