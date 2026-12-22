import pytest
import torch

from src.models.torch_models import (MLP, RecurrentClassifier, count_parameters, expected_mlp_params,
                                     expected_recurrent_params)


def test_mlp_shapes_and_params():
    net = MLP(100, (32, 8), 0.3)
    assert net(torch.randn(5, 100)).shape == (5,)
    assert count_parameters(net) == expected_mlp_params(100, (32, 8)) == 100 * 32 + 32 + 32 * 8 + 8 + 8 + 1


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_recurrent_shapes_and_closed_form_params(cell):
    net = RecurrentClassifier(cell, vocab_size=50, emb_dim=16, hidden=12, dropout=0.0)
    ids = torch.randint(1, 50, (4, 9)); lengths = torch.tensor([9, 5, 1, 7])
    assert net(ids, lengths).shape == (4,)
    assert count_parameters(net) == expected_recurrent_params(cell, 50, 16, 12)
    gates = 1 if cell == "rnn" else 4
    # recurrent weights: (gates*H, E) and (gates*H, H), independent of the sequence length
    assert net.rnn.weight_ih_l0.shape == (gates * 12, 16) and net.rnn.weight_hh_l0.shape == (gates * 12, 12)


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_parameter_sharing_and_padding_mask(cell):
    """Same weights for every time step: the parameter count does not depend on T, and adding padding
    after the last real token leaves h_T (hence the output) unchanged."""
    torch.manual_seed(0)
    net = RecurrentClassifier(cell, vocab_size=30, emb_dim=8, hidden=6, dropout=0.0).eval()
    seq = torch.tensor([[3, 7, 9, 2]])
    padded = torch.tensor([[3, 7, 9, 2, 0, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        a = net(seq, torch.tensor([4])); b = net(padded, torch.tensor([4]))
    assert torch.allclose(a, b, atol=1e-6)


def test_simple_rnn_equation_matches_manual_recurrence():
    """h_t = tanh(W_xh x_t + b_xh + W_hh h_{t-1} + b_hh), the same W at every t."""
    torch.manual_seed(1)
    net = RecurrentClassifier("rnn", vocab_size=10, emb_dim=4, hidden=3, dropout=0.0).eval()
    ids = torch.tensor([[1, 4, 6]])
    r = net.rnn
    h = torch.zeros(3)
    for t in range(3):
        x = net.embedding.weight[ids[0, t]]
        h = torch.tanh(r.weight_ih_l0 @ x + r.bias_ih_l0 + r.weight_hh_l0 @ h + r.bias_hh_l0)
    with torch.no_grad():
        assert torch.allclose(net.last_hidden(ids, torch.tensor([3]))[0], h, atol=1e-6)


def test_lstm_equations_match_manual_recurrence():
    torch.manual_seed(2)
    net = RecurrentClassifier("lstm", vocab_size=10, emb_dim=4, hidden=3, dropout=0.0).eval()
    ids = torch.tensor([[2, 5, 8, 1]])
    r = net.rnn
    W, U, b = r.weight_ih_l0, r.weight_hh_l0, r.bias_ih_l0 + r.bias_hh_l0
    h, c = torch.zeros(3), torch.zeros(3)
    for t in range(4):
        z = W @ net.embedding.weight[ids[0, t]] + U @ h + b
        i, f, g, o = z[:3].sigmoid(), z[3:6].sigmoid(), z[6:9].tanh(), z[9:].sigmoid()   # PyTorch gate order
        c = f * c + i * g                                                                # cell state
        h = o * torch.tanh(c)                                                            # hidden state
    with torch.no_grad():
        assert torch.allclose(net.last_hidden(ids, torch.tensor([4]))[0], h, atol=1e-6)
