"""Single entry point to the evaluation sets, so that every model sees exactly the same observations."""
import pandas as pd

from src.paths import CORPUS_CSV, EXTERNAL_CSV, ROBUSTNESS_CSV


def load_sets() -> dict:
    corpus = pd.read_csv(CORPUS_CSV)
    binary = corpus[corpus.label.notna()].copy()
    binary["label"] = binary["label"].astype(int)
    ext = pd.read_csv(EXTERNAL_CSV)
    rob = pd.read_csv(ROBUSTNESS_CSV)
    return {
        "train": binary[binary.split == "train"].reset_index(drop=True),
        "val": binary[binary.split == "val"].reset_index(drop=True),
        "test": binary[binary.split == "test"].reset_index(drop=True),
        # spam is NOT phishing: these rows only measure how often a model raises an alert on spam
        "spam_probe": corpus[(corpus.label_original == "spam") & (corpus.split == "test")].reset_index(drop=True),
        "external": ext[ext.label.notna()].assign(label=lambda d: d.label.astype(int)).reset_index(drop=True),
        "external_spam_probe": ext[ext.label_original == "spam"].reset_index(drop=True),
        "robustness": rob.reset_index(drop=True),
    }
