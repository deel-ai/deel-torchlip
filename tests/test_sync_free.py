# -*- coding: utf-8 -*-
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
"""Hot paths must not read device values on the host (a sync on GPU)."""

import pytest
import torch

from deel.torchlip import BatchCentering
from deel.torchlip import BatchLipNorm
from deel.torchlip import SpectralConv2d
from deel.torchlip.normalizers import bjorck_normalization
from deel.torchlip.utils import set_bjorck_recheck


class HostReads:
    """Count Tensor.item() and Tensor.__bool__() calls inside the context."""

    def __enter__(self):
        self.count = 0
        self._item, self._bool = torch.Tensor.item, torch.Tensor.__bool__

        def item(t):
            self.count += 1
            return self._item(t)

        def bool_(t):
            self.count += 1
            return self._bool(t)

        torch.Tensor.item, torch.Tensor.__bool__ = item, bool_
        return self

    def __exit__(self, *exc):
        torch.Tensor.item, torch.Tensor.__bool__ = self._item, self._bool


@pytest.mark.parametrize("smallest_singular_value", [0.3, 2e-3])
def test_bjorck_fixed_iterations_match_tested_loop(smallest_singular_value):
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(32, 32))
    v, _ = torch.linalg.qr(torch.randn(288, 32))
    s = torch.logspace(0, float(torch.log10(torch.tensor(smallest_singular_value))), 32)
    w0 = (u @ torch.diag(s) @ v.T).reshape(32, 32, 3, 3)
    upstream = torch.randn_like(w0)

    w1 = w0.clone().requires_grad_(True)
    out1, n_iter = bjorck_normalization(w1, return_n_iter=True)
    (out1 * upstream).sum().backward()

    w2 = w0.clone().requires_grad_(True)
    with HostReads() as reads:
        out2 = bjorck_normalization(w2, n_iter=n_iter)
    (out2 * upstream).sum().backward()

    assert reads.count == 0
    assert torch.equal(out1, out2)
    assert torch.equal(w1.grad, w2.grad)


def test_bjorck_parametrization_tests_convergence_every_recheck_only():
    torch.manual_seed(0)
    conv = set_bjorck_recheck(SpectralConv2d(8, 8, 3, padding=1), 3)
    # registering the parametrizations already evaluated them: loading a
    # state_dict resets the count, as for any new weights
    conv.load_state_dict(conv.state_dict())
    x = torch.randn(2, 8, 6, 6)
    reads = []
    for _ in range(4):
        with HostReads() as r:
            conv(x)
        reads.append(r.count)
    assert reads[0] > 0 and reads[3] > 0  # calls 0 and 3 test convergence
    assert reads[1] == reads[2] == 0


@pytest.mark.parametrize(
    "make_layer",
    [
        lambda: BatchCentering(4),
        lambda: BatchLipNorm(4),
        lambda: BatchLipNorm(4, centering=False),
    ],
)
def test_batch_lip_norm_has_no_host_reads(make_layer):
    torch.manual_seed(0)
    layer = make_layer()
    with HostReads() as reads:
        layer.eval()
        before_training = layer(torch.randn(5, 4, 3, 3))
        layer.train()
        for _ in range(3):
            layer(torch.randn(5, 4, 3, 3) * 2 + 1)
        layer.eval()
        outputs = [layer(torch.randn(5, 4, 3, 3)) for _ in range(2)]
    assert reads.count == 0
    assert all(torch.isfinite(y).all() for y in [before_training] + outputs)


def test_batch_centering_eval_uses_mean_of_batch_means():
    torch.manual_seed(0)
    bc = BatchCentering(4)
    batches = [torch.randn(5, 4, 3, 3) * 2 + i for i in range(3)]
    for batch in batches:
        bc(batch)
    bc.eval()
    x = torch.randn(2, 4, 3, 3)
    mean = torch.stack([b.mean(dim=(0, 2, 3)) for b in batches]).mean(dim=0)
    for _ in range(2):  # first call compresses the running sums, second reuses them
        torch.testing.assert_close(bc(x), x - mean.view(1, -1, 1, 1))
