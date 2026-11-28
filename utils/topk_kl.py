# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Shared Student-selected support for whole-sequence distribution losses."""

from __future__ import annotations

import torch

DEFAULT_KL_TOP_K = 512


def validate_kl_top_k(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("algorithm.kl_top_k must be a positive integer.")
    return value


def student_topk_logits(
    student: torch.Tensor,
    teacher: torch.Tensor | None = None,
    *,
    top_k: int = DEFAULT_KL_TOP_K,
    return_indices: bool = False,
):
    """Select independently at every position, before any FP32 softmax."""
    top_k = validate_kl_top_k(top_k)
    if student.ndim < 2 or not student.is_floating_point() or student.shape[-1] < 1:
        raise ValueError("Top-k KL requires floating logits with a nonempty vocabulary.")
    if teacher is not None and (teacher.shape != student.shape or teacher.device != student.device):
        raise ValueError("Student and Teacher logits must have equal shapes and devices.")
    if top_k >= student.shape[-1]:
        values = (student, None if teacher is None else teacher.detach())
        if return_indices:
            indices = torch.arange(student.shape[-1], device=student.device).expand(student.shape)
            return (*values, indices)
        return values
    indices = student.detach().topk(top_k, dim=-1, sorted=False).indices
    selected = student.gather(-1, indices)
    reference = None if teacher is None else teacher.detach().gather(-1, indices)
    return (selected, reference, indices) if return_indices else (selected, reference)
