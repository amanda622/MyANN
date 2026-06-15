"""Tests for the MLP builder."""

from __future__ import annotations

import torch
import torch.nn as nn

from myann.network import build_mlp, make_activation


def test_output_dimension_matches_n_outputs():
    net = build_mlp(n_features=4, hidden_layer_sizes=(8,), n_outputs=3)
    out = net(torch.randn(5, 4))
    assert out.shape == (5, 3)


def test_hidden_layer_widths():
    net = build_mlp(n_features=4, hidden_layer_sizes=(8, 6), n_outputs=2)
    linears = [m for m in net if isinstance(m, nn.Linear)]
    assert [m.in_features for m in linears] == [4, 8, 6]
    assert [m.out_features for m in linears] == [8, 6, 2]


def test_negative_size_inserts_dropout():
    net = build_mlp(n_features=3, hidden_layer_sizes=(8, -0.3, 4), n_outputs=1)
    dropouts = [m for m in net if isinstance(m, nn.Dropout)]
    assert len(dropouts) == 1
    assert dropouts[0].p == 0.3


def test_no_final_activation():
    # Last module must be the output Linear (logits), not an activation.
    net = build_mlp(n_features=2, hidden_layer_sizes=(4,), n_outputs=2)
    assert isinstance(net[-1], nn.Linear)


def test_make_activation_unknown_raises():
    import pytest

    with pytest.raises(ValueError):
        make_activation("not-an-activation")
