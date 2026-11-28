# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Privileged context selection shared by TRA and FKL."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping

import torch

from utils.algorithm_runtime import (
    apply_generation_chat_template,
    controller_questions_and_answers,
    require_chat_template_tokenizer,
    require_train_template,
    require_training_sampling,
)
from utils.answer_mismatch import choose_mismatched_answers
from utils.answer_verifier import extract_final_answer
from utils.eval import load_dataset_records
from utils.prompts import ANSWER_PROMPT, render_prompt_from_record
from utils.topk_kl import validate_kl_top_k

from .algorithm_base import AlgorithmPlugin

PRIVILEGE_TYPES = ("solution", "mismatched_solution", "answer", "matched_answer", "mismatched_answer")


class PrivilegedAlgorithm(AlgorithmPlugin):
    """Align a LoRA policy with its frozen, privileged base model."""

    requires_frozen_reference = True
    privileged = True

    def __init__(self, *, tokenizer, runtime):
        self._tokenizer = require_chat_template_tokenizer(tokenizer)
        self._train_template = require_train_template(runtime)
        self._sampling = require_training_sampling(runtime)
        self._enable_thinking = runtime.enable_thinking
        self._max_prompt_length = runtime.max_prompt_length
        self._privilege = runtime.algorithm.get("privilege", "solution")
        if self._privilege not in PRIVILEGE_TYPES:
            raise ValueError(f"algorithm.privilege must be one of {PRIVILEGE_TYPES}.")
        if runtime.algorithm.get("privileged", True) is not True:
            raise ValueError("TRA and FKL require algorithm.privileged=true.")
        if runtime.algorithm.get("loss_aggregation", "token") != "token":
            raise ValueError("TRA and FKL require token loss aggregation.")
        if runtime.algorithm.get("teacher_sync_interval", -1) != -1:
            raise ValueError("The privileged Teacher must remain the frozen base model.")
        if runtime.algorithm.get("kl_token_clip") is not None:
            raise ValueError("TRA and FKL require kl_token_clip=null.")
        temperature = runtime.algorithm.get("kl_temperature", 1.0)
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("kl_temperature must be positive and finite.")
        self._temperature = float(temperature)
        self._top_k = validate_kl_top_k(runtime.algorithm.get("kl_top_k", 512))
        self._seed = runtime.seed
        self._dataset = runtime.training_dataset
        self._pool = None
        self._pool_digest = None

    @classmethod
    def from_runtime_config(cls, tokenizer, runtime):
        return cls(tokenizer=tokenizer, runtime=runtime)

    def _records(self, signals):
        questions, _ = controller_questions_and_answers(signals)
        records = signals.get("records")
        if not isinstance(records, list) or len(records) != len(questions):
            raise ValueError("Training records must align with questions.")
        required = "solution" if self._privilege == "solution" else "answer"
        for record, question in zip(records, questions, strict=True):
            if not isinstance(record, Mapping) or record.get("question") != question:
                raise ValueError("Training records must preserve question order.")
            if self._privilege != "mismatched_solution" and (
                record.get(required) is None or not str(record[required]).strip()
            ):
                raise ValueError(f"The selected privilege requires a non-empty {required}.")
        return records

    def _render(self, messages):
        return apply_generation_chat_template(
            self._tokenizer, messages, enable_thinking=self._enable_thinking
        )

    def _token_count(self, prompt):
        encoded = self._tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if isinstance(encoded, torch.Tensor):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return len(encoded)

    def _check_prompt(self, prompt):
        if self._max_prompt_length is not None and self._token_count(prompt) > self._max_prompt_length:
            raise ValueError("Rendered prompt exceeds controller.data.max_prompt_length.")
        return prompt

    def _question(self, record):
        return render_prompt_from_record(self._train_template, record)

    def _solution_prompt(self, record, example):
        def render(solution):
            return self._render(
                [
                    {"role": "user", "content": self._question(example)},
                    {"role": "assistant", "content": solution},
                    {"role": "user", "content": self._question(record)},
                ]
            )

        solution = example["solution"]
        prompt = render(solution)
        if self._max_prompt_length is None or self._token_count(prompt) <= self._max_prompt_length:
            return prompt
        best = self._check_prompt(render(""))
        lower, upper = 0, len(solution)
        while lower <= upper:
            middle = (lower + upper) // 2
            candidate = render(solution[:middle])
            if self._token_count(candidate) <= self._max_prompt_length:
                best, lower = candidate, middle + 1
            else:
                upper = middle - 1
        return best

    def _answer_prompt(self, record, answer):
        content = render_prompt_from_record(
            ANSWER_PROMPT, {"student_prompt": self._question(record), "answer": answer}
        )
        return self._check_prompt(self._render([{"role": "user", "content": content}]))

    def _load_pool(self):
        if self._pool is None:
            if self._dataset is None:
                raise ValueError("mismatched_solution requires controller.data.train.")
            self._pool = [
                {"question": row["question"], "solution": row.get("solution")}
                for row in load_dataset_records(self._dataset)
            ]
            if any(not isinstance(row["solution"], str) or not row["solution"].strip() for row in self._pool):
                raise ValueError("Every demonstration candidate requires a non-empty solution.")
            self._pool_digest = hashlib.sha256(
                json.dumps(self._pool, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
        return self._pool

    def _example(self, record, batch_id):
        eligible = [row for row in self._load_pool() if row["question"].strip() != record["question"].strip()]
        if not eligible:
            raise ValueError("mismatched_solution requires a different question in the training set.")
        identity = json.dumps([self._seed, batch_id, record["question"]], ensure_ascii=False)
        seed = int.from_bytes(hashlib.sha256(identity.encode()).digest(), "big")
        return eligible[random.Random(seed).randrange(len(eligible))]

    def collect_actor_signals(self, signals):
        records = self._records(signals)
        return {
            "prompts": [
                self._check_prompt(self._render([{"role": "user", "content": self._question(row)}]))
                for row in records
            ],
            "sampling": self._sampling,
            "return_signals": {
                "responses": True,
                "response_ids": True,
                "prompt_ids": True,
                "prompt_indices": True,
                "response_truncated": True,
                "response_logprobs": False,
                "topk": {"enabled": False, "top_k": 0},
            },
        }

    def collect_learner_signals(self, signals):
        records = self._records(signals)
        trajectory = signals.get("traj")
        if not isinstance(trajectory, Mapping):
            raise ValueError("A trajectory mapping is required.")
        indices = trajectory.get("prompt_indices")
        if (
            not isinstance(indices, torch.Tensor)
            or indices.ndim != 1
            or indices.dtype not in {torch.int32, torch.int64}
        ):
            raise ValueError("prompt_indices must be a one-dimensional integer tensor.")
        indices = indices.tolist()
        if any(not 0 <= index < len(records) for index in indices):
            raise ValueError("prompt_indices contains an out-of-range index.")
        batch_id = signals.get("batch_id")
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError("A stable batch_id is required.")
        if self._privilege in {"solution", "mismatched_solution"}:
            examples = (
                records
                if self._privilege == "solution"
                else [self._example(row, batch_id) for row in records]
            )
            prompts = [
                self._solution_prompt(row, example) for row, example in zip(records, examples, strict=True)
            ]
            return {"teacher_prompts": [prompts[index] for index in indices]}
        answers = [str(records[index]["answer"]) for index in indices]
        if self._privilege in {"matched_answer", "mismatched_answer"}:
            responses = trajectory.get("responses", signals.get("responses"))
            if (
                not isinstance(responses, list)
                or len(responses) != len(indices)
                or not all(isinstance(row, str) for row in responses)
            ):
                raise ValueError("Answer selection requires rollout-aligned response strings.")
            if self._privilege == "matched_answer":
                answers = [
                    answer if found else gold
                    for response, gold in zip(responses, answers, strict=True)
                    for answer, found in [extract_final_answer(response)]
                ]
            else:
                choices = choose_mismatched_answers(
                    records,
                    indices,
                    responses,
                    seed=self._seed,
                    batch_id=batch_id,
                    expected_replies=int(self._sampling["n"]),
                )
                answers = [choice["answer"] for choice in choices]
        return {
            "teacher_prompts": [
                self._answer_prompt(records[index], answer)
                for index, answer in zip(indices, answers, strict=True)
            ]
        }

    def training_state_dict(self):
        if self._privilege == "mismatched_solution":
            self._load_pool()
        return {
            "version": 1,
            "privilege": self._privilege,
            "temperature": self._temperature,
            "kl_top_k": self._top_k,
            "seed": self._seed,
            "pool_digest": self._pool_digest,
            "loss_aggregation": "token",
            "teacher": "frozen_base",
        }

    def load_training_state_dict(self, state, *, step):
        if not state and step == 0:
            return
        if not isinstance(state, Mapping) or dict(state) != self.training_state_dict():
            raise ValueError("Checkpoint algorithm or privilege settings do not match this run.")
