"""PyTorch models: MLP on TF-IDF, and Many-to-One SimpleRNN / LSTM on token ids.

All three output ONE logit z; the phishing probability is y_hat = sigmoid(z) (sigmoid applied in the loss
BCEWithLogitsLoss for numerical stability, and at inference).

SimpleRNN (Elman, tanh), shared parameters W_xh, W_hh, b at every time step t:
    h_t = tanh(W_xh x_t + b_xh + W_hh h_{t-1} + b_hh)
LSTM (gates i, f, g, o; cell state c_t; hidden state h_t), same weights at every t:
    i_t = sigmoid(W_ii x_t + b_ii + W_hi h_{t-1} + b_hi)      input gate
    f_t = sigmoid(W_if x_t + b_if + W_hf h_{t-1} + b_hf)      forget gate
    g_t = tanh   (W_ig x_t + b_ig + W_hg h_{t-1} + b_hg)      candidate cell
    o_t = sigmoid(W_io x_t + b_io + W_ho h_{t-1} + b_ho)      output gate
    c_t = f_t * c_{t-1} + i_t * g_t                           cell state
    h_t = o_t * tanh(c_t)                                     hidden state
Many-to-One: the classifier reads h_T, the hidden state at the LAST REAL token (padding is skipped with
pack_padded_sequence, so <pad> never updates the state).
Note: PyTorch keeps two bias vectors (b_ih and b_hh); Keras keeps one. Parameter counts differ by that.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class MLP(nn.Module):
    """TF-IDF input -> [Dense -> ReLU -> Dropout] x len(hidden) -> Dense(1) (sigmoid in loss/inference)."""

    def __init__(self, input_dim: int, hidden=(256, 64), dropout=0.3):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RecurrentClassifier(nn.Module):
    """Token ids -> Embedding -> SimpleRNN | LSTM (1 layer, unidirectional) -> Dropout -> Dense(1)."""

    def __init__(self, cell: str, vocab_size: int, emb_dim=64, hidden=64, dropout=0.3):
        super().__init__()
        self.cell = cell
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        if cell == "rnn":
            self.rnn = nn.RNN(emb_dim, hidden, batch_first=True, nonlinearity="tanh")
        elif cell == "lstm":
            self.rnn = nn.LSTM(emb_dim, hidden, batch_first=True)
        else:
            raise ValueError(cell)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def last_hidden(self, ids, lengths):
        emb = self.embedding(ids)                                         # (B, T, E)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        # the oneDNN (mkldnn) LSTM kernel of torch 2.16 on CPU fails for a batch of ONE sequence
        # ("could not create a primitive"); the native kernel gives bit-identical outputs (checked: max |dp| = 0)
        prev = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            _, state = self.rnn(packed)
        finally:
            torch.backends.mkldnn.enabled = prev
        h_n = state[0] if self.cell == "lstm" else state                  # (1, B, H)
        return h_n[-1]                                                    # (B, H) = h_T of each sequence

    def forward(self, ids, lengths):
        return self.out(self.dropout(self.last_hidden(ids, lengths))).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expected_recurrent_params(cell, vocab_size, emb_dim, hidden):
    """Closed-form parameter count (PyTorch convention, two bias vectors per gate)."""
    gates = 1 if cell == "rnn" else 4
    rec = gates * (hidden * emb_dim + hidden * hidden + 2 * hidden)
    return vocab_size * emb_dim + rec + hidden + 1


def expected_mlp_params(input_dim, hidden):
    n, d = 0, input_dim
    for h in hidden:
        n += d * h + h
        d = h
    return n + d + 1
