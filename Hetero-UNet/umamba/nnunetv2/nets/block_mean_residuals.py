"""Fixed equal-weight history aggregation for the F-Mean control experiment.

F-Mean answers two questions that the trained F model cannot answer on its own:
``F - F-Mean`` isolates the contribution of *learned* source weights, and
``F-Mean - A`` isolates the contribution of grouped history reuse itself.

This module is the only intended difference from F. It deliberately has no
learnable parameters, no Mamba and no nnU-Net imports, so its axes, numerical
behavior and gradients can be checked on a CPU. The grouping, residual-delta
history and aggregation positions are inherited verbatim from
``BlockAttnResMambaEncoder``; only the weight rule changes from a learned
softmax to the constant ``alpha_i = 1 / N`` over the currently visible sources.

Boundary conditioning is rejected by design: F-Mean, like F, never injects a
boundary map. Accepting one silently would turn the control into a different
experiment.
"""

import math
from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn


class MeanHistoryAggregator(nn.Module):
    """Average all visible history sources with constant weight ``1 / N``.

    Each history tensor has shape ``[batch, tokens, channels]``. The output is
    the arithmetic mean over sources at every token and channel, i.e. the
    uniform-weight special case of ``DepthAttentionAggregator``. There are no
    queries, no scores and no softmax; the module holds no parameters and no
    buffers, so a checkpoint contains nothing that could drift from ``1 / N``.

    Half/bfloat16 inputs are accumulated in float32 and returned in their
    original dtype, mirroring the numerical contract of the F aggregator.
    ``validate_finite`` is intended for tests and diagnostic runs and is
    disabled by default because tensor-to-bool checks synchronize the GPU.
    """

    def __init__(self, hidden_size: int, validate_finite: bool = False) -> None:
        super().__init__()
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        self.hidden_size = hidden_size
        self.validate_finite = validate_finite

    def _validate_inputs(self, history: Sequence[Tensor], boundary: Optional[Tensor]) -> Tensor:
        if boundary is not None:
            raise ValueError("F-Mean aggregation is unconditioned; boundary injection is not part of this control")
        if isinstance(history, Tensor) or not isinstance(history, (tuple, list)) or not history:
            raise ValueError("history must be a nonempty list or tuple of [B, L, C] tensors")
        first = history[0]
        if not isinstance(first, Tensor) or first.ndim != 3:
            raise ValueError("each history source must have shape [B, L, C]")
        if min(first.shape) < 1 or first.shape[-1] != self.hidden_size:
            raise ValueError("history must have nonempty dimensions and the configured channel count")
        if not first.is_floating_point():
            raise TypeError("history sources must have a floating-point dtype")
        for source in history:
            if not isinstance(source, Tensor) or source.shape != first.shape:
                raise ValueError("all history sources must have the same [B, L, C] shape")
            if source.device != first.device or source.dtype != first.dtype:
                raise ValueError("all history sources must have the same device and dtype")
            if self.validate_finite and not bool(torch.isfinite(source).all()):
                raise ValueError("history sources must contain only finite values")
        return first

    def forward(
        self,
        history: Sequence[Tensor],
        boundary: Optional[Tensor] = None,
        return_weights: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        first = self._validate_inputs(history, boundary)
        count = len(history)
        compute_dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
        output = torch.zeros_like(first, dtype=compute_dtype)
        for source in history:
            output = output + source.to(dtype=compute_dtype)
        output = (output / count).to(dtype=first.dtype)
        if return_weights:
            weights = torch.full(
                (*first.shape[:2], count), 1.0 / count,
                dtype=compute_dtype, device=first.device,
            )
            return output, weights
        return output
