"""Fit / save / load the four models behind ONE interface: model.predict_proba(list_of_texts) -> P(phishing).

Each saved model carries its own fitted preprocessor (TF-IDF vectoriser or vocabulary + max_len), so the app
and the evaluation scripts can never pair a model with the wrong preprocessing.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.torch_models import MLP, RecurrentClassifier, count_parameters
from src.preprocessing.features import make_tfidf
from src.preprocessing.sequences import Vocab, encode_batch
from src.training.torch_train import SequenceData, TabularData, predict_proba, set_seed, train

MODEL_NAMES = ("logreg", "mlp", "simplernn", "lstm")
DISPLAY = {"logreg": "Logistic Regression", "mlp": "MLP", "simplernn": "SimpleRNN", "lstm": "LSTM"}


def pos_weight_value(y, mode):
    y = np.asarray(y)
    return float((y == 0).sum() / max(1, (y == 1).sum())) if mode == "balanced" else None


# ------------------------------------------------------------------------------------------ Logistic Regression
class LogRegModel:
    name = "logreg"

    def __init__(self, pipe=None, cfg=None):
        self.pipe, self.cfg = pipe, cfg or {}

    @classmethod
    def fit(cls, texts, y, cfg, norm=None, seed=0, **_):
        t0 = time.perf_counter()
        pipe = Pipeline([("tfidf", make_tfidf(cfg["features"], norm, cfg.get("min_df", 2))),
                         ("clf", LogisticRegression(C=cfg["C"], class_weight=cfg.get("class_weight"),
                                                    max_iter=5000, solver="liblinear", random_state=seed))])
        pipe.fit(list(texts), np.asarray(y))
        m = cls(pipe, dict(cfg))
        m.history = {"train_seconds": time.perf_counter() - t0}
        return m

    def predict_proba(self, texts):
        return self.pipe.predict_proba(list(texts))[:, 1]

    def n_params(self):
        clf = self.pipe.named_steps["clf"]
        return int(clf.coef_.size + clf.intercept_.size)

    def n_features(self):
        return int(self.pipe.named_steps["clf"].coef_.shape[1])

    def save(self, d: Path):
        joblib.dump(self.pipe, d / "models" / "logreg.joblib")
        (d / "models" / "logreg.json").write_text(json.dumps({"name": self.name, "cfg": self.cfg}, indent=2))
        return [d / "models" / "logreg.joblib"]

    @classmethod
    def load(cls, d: Path):
        cfg = json.loads((d / "models" / "logreg.json").read_text())["cfg"]
        return cls(joblib.load(d / "models" / "logreg.joblib"), cfg)


# ------------------------------------------------------------------------------------------ MLP
class MLPModel:
    name = "mlp"

    def __init__(self, vec=None, net=None, cfg=None):
        self.vec, self.net, self.cfg = vec, net, cfg or {}

    @classmethod
    def fit(cls, texts, y, cfg, val_texts=None, val_y=None, norm=None, seed=0, vec=None, verbose=False, **_):
        if vec is None:                         # identical TF-IDF to the LR (fitted on the same train texts)
            vec = make_tfidf(cfg["features"], norm, cfg.get("min_df", 2)).fit(list(texts))
        Xtr, Xva = vec.transform(list(texts)), vec.transform(list(val_texts))
        set_seed(seed)
        net = MLP(Xtr.shape[1], tuple(cfg["hidden"]), cfg["dropout"])
        net, hist = train(net, TabularData(Xtr, y), TabularData(Xva, val_y), lr=cfg["lr"],
                          weight_decay=cfg.get("weight_decay", 0.0), batch_size=cfg["batch_size"],
                          max_epochs=cfg.get("max_epochs", 40), patience=cfg.get("patience", 6),
                          pos_weight=pos_weight_value(y, cfg.get("pos_weight")), clip=cfg.get("clip", 1.0),
                          seed=seed, verbose=verbose)
        m = cls(vec, net, dict(cfg, input_dim=Xtr.shape[1]))
        m.history = hist
        return m

    def predict_proba(self, texts):
        return predict_proba(self.net, TabularData(self.vec.transform(list(texts))))

    def n_params(self):
        return count_parameters(self.net)

    def save(self, d: Path):
        joblib.dump(self.vec, d / "vectorizers" / "mlp_tfidf.joblib")
        torch.save(self.net.state_dict(), d / "models" / "mlp.pt")
        (d / "models" / "mlp.json").write_text(json.dumps({"name": self.name, "cfg": self.cfg}, indent=2))
        return [d / "vectorizers" / "mlp_tfidf.joblib", d / "models" / "mlp.pt"]

    @classmethod
    def load(cls, d: Path):
        cfg = json.loads((d / "models" / "mlp.json").read_text())["cfg"]
        net = MLP(cfg["input_dim"], tuple(cfg["hidden"]), cfg["dropout"])
        net.load_state_dict(torch.load(d / "models" / "mlp.pt", weights_only=True))
        net.eval()
        return cls(joblib.load(d / "vectorizers" / "mlp_tfidf.joblib"), net, cfg)


# ------------------------------------------------------------------------------------------ SimpleRNN / LSTM
class RecurrentModel:
    def __init__(self, cell, vocab=None, net=None, cfg=None):
        self.cell, self.vocab, self.net, self.cfg = cell, vocab, net, cfg or {}
        self.name = "simplernn" if cell == "rnn" else "lstm"

    @classmethod
    def fit(cls, texts, y, cfg, val_texts=None, val_y=None, norm=None, seed=0, vocab=None, cell="lstm",
            verbose=False, **_):
        if vocab is None:
            vocab = Vocab.build(list(texts), min_freq=cfg.get("min_freq", 2), norm=norm)
        L = cfg["max_len"]
        tr = SequenceData(*encode_batch(list(texts), vocab, L)[:2], y)
        va = SequenceData(*encode_batch(list(val_texts), vocab, L)[:2], val_y)
        set_seed(seed)
        net = RecurrentClassifier(cell, len(vocab), cfg["emb_dim"], cfg["hidden"], cfg["dropout"])
        net, hist = train(net, tr, va, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                          batch_size=cfg["batch_size"], max_epochs=cfg.get("max_epochs", 40),
                          patience=cfg.get("patience", 6), pos_weight=pos_weight_value(y, cfg.get("pos_weight")),
                          clip=cfg.get("clip", 1.0), seed=seed, verbose=verbose)
        m = cls(cell, vocab, net, dict(cfg, vocab_size=len(vocab)))
        m.history = hist
        return m

    def predict_proba(self, texts):
        ids, lengths, _ = encode_batch(list(texts), self.vocab, self.cfg["max_len"])
        return predict_proba(self.net, SequenceData(ids, lengths))

    def n_params(self):
        return count_parameters(self.net)

    def save(self, d: Path):
        self.vocab.to_json(d / "tokenizers" / f"{self.name}_vocab.json")
        torch.save(self.net.state_dict(), d / "models" / f"{self.name}.pt")
        (d / "models" / f"{self.name}.json").write_text(
            json.dumps({"name": self.name, "cell": self.cell, "cfg": self.cfg}, indent=2))
        return [d / "tokenizers" / f"{self.name}_vocab.json", d / "models" / f"{self.name}.pt"]

    @classmethod
    def load(cls, d: Path, name):
        meta = json.loads((d / "models" / f"{name}.json").read_text())
        cfg = meta["cfg"]
        vocab = Vocab.from_json(d / "tokenizers" / f"{name}_vocab.json")
        net = RecurrentClassifier(meta["cell"], len(vocab), cfg["emb_dim"], cfg["hidden"], cfg["dropout"])
        net.load_state_dict(torch.load(d / "models" / f"{name}.pt", weights_only=True))
        net.eval()
        return cls(meta["cell"], vocab, net, cfg)


def fit_model(name, texts, y, cfg, **kw):
    if name == "logreg":
        return LogRegModel.fit(texts, y, cfg, **kw)
    if name == "mlp":
        return MLPModel.fit(texts, y, cfg, **kw)
    return RecurrentModel.fit(texts, y, cfg, cell="rnn" if name == "simplernn" else "lstm", **kw)


def load_model(name, d: Path):
    if name == "logreg":
        return LogRegModel.load(d)
    if name == "mlp":
        return MLPModel.load(d)
    return RecurrentModel.load(d, name)
