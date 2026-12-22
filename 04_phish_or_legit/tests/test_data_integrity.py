"""Leakage and label-consistency checks on the processed files (skipped if the data were not built)."""
import pandas as pd
import pytest

from src.data.build_dataset import _key
from src.paths import CORPUS_CSV, EXTERNAL_CSV, ROBUSTNESS_CSV

pytestmark = pytest.mark.skipif(not CORPUS_CSV.exists(), reason="run python -m src.data.build_dataset first")


@pytest.fixture(scope="module")
def corpus():
    return pd.read_csv(CORPUS_CSV)


def test_schema_and_ids(corpus):
    for col in ("id", "text", "label", "label_original", "source", "channel", "language", "is_synthetic", "group_id", "split"):
        assert col in corpus
    assert corpus.id.is_unique and corpus.text.str.len().min() > 0
    assert set(corpus.split) == {"train", "val", "test"} and (corpus.is_synthetic == 0).all()


def test_label_mapping_spam_is_not_phishing(corpus):
    assert set(corpus[corpus.label_original == "ham"].label) == {0}
    assert set(corpus[corpus.label_original == "smishing"].label) == {1}
    assert corpus[corpus.label_original == "spam"].label.isna().all()


def test_no_group_or_text_shared_between_partitions(corpus):
    assert (corpus.groupby("group_id").split.nunique() == 1).all()
    keys = corpus.assign(k=corpus.text.map(_key))
    assert (keys.groupby("k").split.nunique() == 1).all()
    assert (keys.groupby("k").label_original.nunique() == 1).all()       # no conflicting duplicates left


def test_stratification(corpus):
    b = corpus[corpus.label.notna()]
    rates = b.groupby("split").label.mean()
    assert rates.max() - rates.min() < 0.02
    sizes = b.split.value_counts(normalize=True)
    assert abs(sizes["train"] - 0.70) < 0.03 and abs(sizes["test"] - 0.15) < 0.03


@pytest.mark.skipif(not EXTERNAL_CSV.exists(), reason="external set not built")
def test_external_is_disjoint_from_corpus(corpus):
    ext = pd.read_csv(EXTERNAL_CSV)
    assert not set(ext.text.map(_key)) & set(corpus.text.map(_key))
    assert set(ext[ext.source == "smishtank_2024"].label) == {1}
    assert set(ext[ext.label_original == "ham"].label) == {0}
    assert ext[ext.label_original == "spam"].label.isna().all()


@pytest.mark.skipif(not ROBUSTNESS_CSV.exists(), reason="robustness set not built")
def test_synthetic_sets_are_flagged():
    assert (pd.read_csv(ROBUSTNESS_CSV).is_synthetic == 1).all()


@pytest.mark.skipif(not EXTERNAL_CSV.exists(), reason="external set not built")
def test_external_text_not_written_to_versioned_reports():
    """SmishTank / ExAIS have no explicit licence: their messages must not appear in reports/ or notebooks/."""
    from src.paths import ROOT
    ext = pd.read_csv(EXTERNAL_CSV)
    needles = [t for t in ext.text.astype(str) if len(t) >= 40]           # long enough to be unambiguous
    files = [p for p in (ROOT / "reports").rglob("*") if p.suffix in {".csv", ".json", ".txt"}]
    files += list((ROOT / "notebooks").glob("*.ipynb"))
    for p in files:
        content = p.read_text(encoding="utf-8", errors="ignore")
        leaked = [t for t in needles if t in content or t.replace('"', '\\"') in content]
        assert not leaked, f"{p.name} contains {len(leaked)} external messages, e.g. {leaked[0][:60]!r}"
