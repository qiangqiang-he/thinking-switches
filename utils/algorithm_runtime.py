# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Inputs shared by the two privileged algorithms."""

from dataclasses import dataclass

from utils import prompts


@dataclass(frozen=True)
class AlgorithmRuntimeConfig:
    train_template: str
    training_sampling: dict
    enable_thinking: bool
    algorithm: dict
    max_prompt_length: int
    seed: int
    training_dataset: dict


def resolve_algorithm_runtime_config(config):
    return AlgorithmRuntimeConfig(
        getattr(prompts, config["run"]["prompts"]["train"]),
        dict(config["algorithm"]["training_sampling"]),
        config["algorithm"].get("enable_thinking", False),
        dict(config["algorithm"]),
        config["controller"]["data"]["max_prompt_length"],
        config["run"]["seed"],
        dict(config["controller"]["data"]["train"]),
    )


def require_chat_template_tokenizer(tokenizer):
    if not callable(getattr(tokenizer, "apply_chat_template", None)) or not callable(tokenizer):
        raise TypeError("A callable chat-template tokenizer is required.")
    return tokenizer


def require_train_template(runtime):
    return runtime.train_template


def require_training_sampling(runtime):
    return dict(runtime.training_sampling)


def apply_generation_chat_template(tokenizer, messages, *, enable_thinking):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def controller_questions_and_answers(signals):
    questions, answers = signals["questions"], signals["answers"]
    if len(questions) != len(answers):
        raise ValueError("Questions and answers must align.")
    return questions, answers
