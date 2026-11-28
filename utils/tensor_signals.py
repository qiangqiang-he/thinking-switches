# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch


def masked_token_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    *,
    finite_only: bool = False,
    shape_error: str = "Token values and masks must have equal shapes.",
) -> torch.Tensor:
    """Compute a safe masked token mean while preserving a gradient graph."""
    if tuple(values.shape) != tuple(mask.shape):
        raise RuntimeError(shape_error)
    valid = mask.to(dtype=torch.bool)
    if finite_only:
        valid = valid & torch.isfinite(values)
    safe_values = torch.where(valid, values, torch.zeros_like(values))
    return safe_values.sum() / valid.sum().to(dtype=values.dtype).clamp_min(1.0)
