# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""The objective contract shared by TRA and FKL."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ObjectiveResult:
    objective: torch.Tensor
    metrics: dict
    valid_token_count: torch.Tensor | int
    token_weighted_metrics: frozenset = frozenset()
    requires_optimizer_step: bool = True


class AlgorithmPlugin:
    requires_frozen_reference = True

    @classmethod
    def from_runtime_config(cls, tokenizer, runtime):
        return cls(tokenizer=tokenizer, runtime=runtime)
