# -*- coding: utf-8 -*-
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# Copyright IRT Antoine de Saint Exupéry et Université Paul Sabatier Toulouse III - All
# rights reserved. DEEL is a research program operated by IVADO, IRT Saint Exupéry,
# CRIAQ and ANITI - https://www.deel.ai/
# =====================================================================================
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

from ..normalizers import bjorck_normalization
from ..normalizers import DEFAULT_BJORCK_MARGIN
from ..normalizers import DEFAULT_BJORCK_RECHECK
from ..normalizers import DEFAULT_EPS_BJORCK
from ..normalizers import DEFAULT_MAXITER_BJORCK


class _BjorckNorm(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        eps: float,
        recheck_every: int = DEFAULT_BJORCK_RECHECK,
        margin: int = DEFAULT_BJORCK_MARGIN,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.recheck_every = recheck_every
        self.margin = margin
        # Iteration count found by the last convergence test. In between tests
        # this count (plus ``margin`` iterations, which absorb the slow drift of
        # the weights since Bjorck converges quadratically) is run without
        # testing, avoiding one host/device synchronization per iteration.
        # Not saved in the state_dict; reset when a state_dict is loaded.
        self._n_iter = None
        self._calls = 0
        self.register_buffer("_w_bjorck", weight.data)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.training:
            if self._n_iter is None or self._calls % max(self.recheck_every, 1) == 0:
                w_bjorck, self._n_iter = bjorck_normalization(
                    weight, self.eps, return_n_iter=True
                )
            else:
                n_iter = min(self._n_iter + self.margin, DEFAULT_MAXITER_BJORCK)
                w_bjorck = bjorck_normalization(weight, self.eps, n_iter=n_iter)
            self._calls += 1
            self._w_bjorck = w_bjorck.data
        else:
            w_bjorck = self._w_bjorck
        return w_bjorck

    def _load_from_state_dict(self, *args, **kwargs):
        # new weights: test the convergence again at the next training call
        self._n_iter = None
        self._calls = 0
        super()._load_from_state_dict(*args, **kwargs)


def set_bjorck_recheck(
    module: nn.Module,
    recheck_every: int,
    margin: int = DEFAULT_BJORCK_MARGIN,
) -> nn.Module:
    r"""
    Set how often the Bjorck parametrizations of ``module`` test convergence.

    The convergence test of :py:func:`deel.torchlip.normalizers.bjorck_normalization`
    reads a device value on the host at each iteration, i.e. one host/device
    synchronization per iteration and per layer. With ``recheck_every = N``, the
    test runs every N training calls only; in between, the last tested iteration
    count plus ``margin`` iterations are run without any synchronization (the
    margin absorbs the slow drift of the weights: Bjorck converges quadratically).
    The 1-Lipschitz bound never depends on convergence; orthogonality may be
    slightly less tight between two tests. ``recheck_every = 1`` (the default)
    restores the exact behaviour. The count is tested again after a
    ``load_state_dict``.

    Args:
        module: model whose Bjorck parametrizations are configured.
        recheck_every: number of training calls between two convergence tests.
        margin: extra iterations run on top of the last tested count.

    Returns:
        The module.
    """
    for m in module.modules():
        if isinstance(m, _BjorckNorm):
            m.recheck_every = recheck_every
            m.margin = margin
    return module


def bjorck_norm(
    module: nn.Module, name: str = "weight", eps: float = DEFAULT_EPS_BJORCK
) -> nn.Module:
    r"""
    Applies Bjorck normalization to a parameter in the given module.

    Bjorck normalization ensures that all eigen values of a vectors remain close or
    equal to one during training. If the dimension of the weight tensor is greater than
    2, it is reshaped to 2D for iteration.
    This is implemented via a Bjorck normalization parametrization.

    .. note::
        It is recommended to use :py:func:`torch.nn.utils.parameterize.spectral_norm`
        before this hook to greatly reduce the number of iterations required.

    See `Sorting out Lipschitz function approximation
    <https://arxiv.org/abs/1811.05381>`_.

    Args:
        module: Containing module.
        name: Name of weight parameter.
        eps: stopping criterion Bjorck algorithm.

    Returns:
        The original module with the Bjorck normalization hook.

    Example:

        >>> m = bjorck_norm(nn.Linear(20, 40), name='weight')
        >>> m
        Linear(in_features=20, out_features=40, bias=True)

    See Also:
        :py:func:`deel.torchlip.normalizers.bjorck_normalization`
    """
    weight = getattr(module, name, None)
    parametrize.register_parametrization(module, name, _BjorckNorm(weight, eps))
    return module


def remove_bjorck_norm(module: nn.Module, name: str = "weight") -> nn.Module:
    r"""
    Removes the Bjorck normalization reparameterization from a module.

    Args:
        module: Containing module.
        name: Name of weight parameter.

    Example:
        >>> m = bjorck_norm(nn.Linear(20, 40))
        >>> remove_bjorck_norm(m)
    """
    for key, m in module.parametrizations[name]._modules.items():
        if isinstance(m, _BjorckNorm):
            if len(module.parametrizations["weight"]) == 1:
                parametrize.remove_parametrizations(module, name)
            else:
                del module.parametrizations[name]._modules[key]
