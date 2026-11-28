# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Privileged forward KL alignment."""

from utils.forward_kl import forward_kl_token_values
from utils.tensor_signals import masked_token_mean

from .algorithm_base import ObjectiveResult
from .privileged import PrivilegedAlgorithm


class FKLPlugin(PrivilegedAlgorithm):
    """Minimize KL(Teacher || Student) on Student-selected vocabulary support."""

    def compute_objective(self, batch, student_logits, teacher_logits):
        values = forward_kl_token_values(
            student_logits, teacher_logits, temperature=self._temperature, top_k=self._top_k
        )
        mask = batch["response_mask"].bool()
        loss = masked_token_mean(values["response_forward_kl"], mask)
        metrics = {
            "fkl_loss": loss.detach(),
            "student_entropy_nats": masked_token_mean(values["response_student_entropy_nats"], mask).detach(),
            "teacher_entropy_nats": masked_token_mean(values["response_teacher_entropy_nats"], mask).detach(),
        }
        return ObjectiveResult(-loss, metrics, mask.sum().detach(), frozenset(metrics))

    def training_state_dict(self):
        return {**super().training_state_dict(), "algorithm": "FKL"}
