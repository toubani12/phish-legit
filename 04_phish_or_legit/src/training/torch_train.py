"""Deterministic CPU training loop shared by MLP, SimpleRNN and LSTM.

Same recipe for the three networks: Adam, BCEWithLogitsLoss (optional pos_weight for class imbalance),
gradient-norm clipping, early stopping on VALIDATION average precision (patience), best weights restored.
"""
import copy
import os
import random
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


def set_seed(seed: int, threads: int = 4):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


class TabularData:
    """Sparse TF-IDF matrix + labels; batches are densified on the fly."""

    def __init__(self, X, y=None):
        self.X = sp.csr_matrix(X, dtype=np.float32)
        self.y = None if y is None else np.asarray(y, np.float32)

    def __len__(self):
        return self.X.shape[0]

    def batch(self, idx):
        return (torch.from_numpy(self.X[idx].toarray()),)


class SequenceData:
    def __init__(self, ids, lengths, y=None):
        self.ids, self.lengths = np.asarray(ids), np.asarray(lengths)
        self.y = None if y is None else np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def batch(self, idx):
        return torch.from_numpy(self.ids[idx]), torch.from_numpy(self.lengths[idx])


@torch.no_grad()
def predict_proba(model, data, batch_size=512):
    model.eval()
    out = []
    for s in range(0, len(data), batch_size):
        idx = np.arange(s, min(s + batch_size, len(data)))
        out.append(torch.sigmoid(model(*data.batch(idx))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(model, tr, va, lr=1e-3, weight_decay=0.0, batch_size=64, max_epochs=30, patience=5,
          pos_weight=None, clip=1.0, seed=0, verbose=False):
    """Returns (best_model, history). history: per-epoch train loss, val loss, val AP, seconds."""
    g = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pw = None if pos_weight is None else torch.tensor(float(pos_weight))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    eval_loss = nn.BCEWithLogitsLoss()                    # unweighted val loss, comparable across configs
    y_tr = torch.from_numpy(tr.y)
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_ap": [], "seconds": []}
    best, best_ap, bad = None, -1.0, 0
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = g.permutation(len(tr))
        tot = 0.0
        for s in range(0, len(tr), batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(*tr.batch(idx)), y_tr[idx])
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(idx)
        p_va = predict_proba(model, va)
        with torch.no_grad():
            pv = torch.from_numpy(np.clip(p_va, 1e-7, 1 - 1e-7))
            vl = float(eval_loss(torch.log(pv / (1 - pv)), torch.from_numpy(va.y)))
        ap = float(average_precision_score(va.y, p_va))
        hist["epoch"].append(epoch); hist["train_loss"].append(tot / len(tr))
        hist["val_loss"].append(vl); hist["val_ap"].append(ap); hist["seconds"].append(time.perf_counter() - t0)
        if verbose:
            print(f"  epoch {epoch:>2} train_loss {tot / len(tr):.4f} val_loss {vl:.4f} val_AP {ap:.4f}")
        if ap > best_ap + 1e-4:
            best_ap, best, bad = ap, copy.deepcopy(model.state_dict()), 0
            hist["best_epoch"] = epoch
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    hist["best_val_ap"] = best_ap
    hist["train_seconds"] = time.perf_counter() - t0
    return model, hist
