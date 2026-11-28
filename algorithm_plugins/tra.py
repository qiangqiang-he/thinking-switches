# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Privileged Teacher reverse alignment."""

import math

from utils.ratio_kl import ratio_kl_scores
from utils.tensor_signals import masked_token_mean

from .algorithm_base import ObjectiveResult
from .privileged import PrivilegedAlgorithm


class TRAPlugin(PrivilegedAlgorithm):
    """Fit detached p * (p/q)^n targets on plausible Student support."""

    def __init__(self, *, tokenizer, runtime):
        super().__init__(tokenizer=tokenizer, runtime=runtime)
        self._fraction = runtime.algorithm.get("tra_plausible_fraction", 0.01)
        self._power = runtime.algorithm.get("tra_ratio_power", 1.0)
        self._alpha = runtime.algorithm.get("tra_loss_alpha", 1.0)
        for name, value in (
            ("tra_plausible_fraction", self._fraction),
            ("tra_ratio_power", self._power),
            ("tra_loss_alpha", self._alpha),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number.")
        if not 0 < self._fraction <= 1 or not 0 <= self._alpha <= 1:
            raise ValueError("tra_plausible_fraction must be in (0,1] and tra_loss_alpha in [0,1].")

    def compute_objective(self, batch, student_logits, teacher_logits):
        values = ratio_kl_scores(
            student_logits,
            teacher_logits,
            temperature=self._temperature,
            plausible_fraction=self._fraction,
            ratio_power=self._power,
            top_k=self._top_k,
        )
        mask = batch["response_mask"].bool()
        loss = self._alpha * masked_token_mean(values["ratio_kl_loss"], mask)
        metrics = {name: masked_token_mean(value, mask).detach() for name, value in values.items()}
        metrics["tra_raw_loss"] = metrics.pop("ratio_kl_loss")
        metrics["tra_loss"] = loss.detach()
        return ObjectiveResult(
            -loss, metrics, mask.sum().detach(), frozenset(metrics), requires_optimizer_step=self._alpha > 0
        )

    def training_state_dict(self):
        return {
            **super().training_state_dict(),
            "algorithm": "TRA",
            "plausible_fraction": self._fraction,
            "ratio_power": self._power,
            "loss_alpha": self._alpha,
        }
