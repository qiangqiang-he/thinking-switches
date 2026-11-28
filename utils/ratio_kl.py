# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Detached p * (p/q)^n targets on the full Student top-k support."""

from __future__ import annotations

import math

import torch

from utils.topk_kl import DEFAULT_KL_TOP_K, student_topk_logits


def ratio_kl_scores(
    student_logits,
    teacher_logits,
    *,
    temperature=1.0,
    top_k=DEFAULT_KL_TOP_K,
    ratio_power=1.0,
):
    """KL(stopgrad(normalize(p * (p/q)^ratio_power)) || p) on Student top-k."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("ratio_temperature must be positive and finite.")
    if (
        isinstance(ratio_power, bool)
        or not isinstance(ratio_power, (int, float))
        or (not math.isfinite(ratio_power))
    ):
        raise ValueError("ratio_power must be a finite real number.")
    student_logits, teacher_logits = student_topk_logits(student_logits, teacher_logits, top_k=top_k)
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    log_p = (student_logits.to(dtype) / temperature).log_softmax(-1)
    with torch.no_grad():
        log_q = (teacher_logits.to(dtype) / temperature).log_softmax(-1)
        target = ((1 + ratio_power) * log_p - ratio_power * log_q).softmax(-1)
        target_xlogx = torch.special.xlogy(target, target).sum(-1)
    loss = target_xlogx - (target * log_p).sum(-1)
    with torch.no_grad():
        p, q = (log_p.exp(), log_q.exp())
        metrics = {
            "teacher_forward_kl": (q * (log_q - log_p)).sum(-1),
            "student_entropy_nats": -(p * log_p).sum(-1),
            "teacher_entropy_nats": -(q * log_q).sum(-1),
            "target_entropy_nats": -target_xlogx,
            "target_max_probability": target.amax(-1),
            "target_mass_error": (target.sum(-1) - 1).abs(),
        }
    return {"ratio_kl_loss": loss, **metrics}
