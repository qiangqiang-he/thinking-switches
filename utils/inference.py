# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Shared CUDA Graph inference and question-only evaluation prompts."""

import os
from pathlib import Path

from utils.algorithm_runtime import apply_generation_chat_template
from utils.prompts import MATH_PROMPT, render_prompt_from_record


def create_engine(policy, engine, *, seed, max_lora_rank, sleep=False):
    from vllm import LLM

    if engine.get("enforce_eager", False) is not False:
        raise ValueError("CUDA Graph is required; enforce_eager must be false.")
    if engine.get("tensor_parallel_size", 1) != 1:
        raise ValueError("Use one replica per GPU; tensor_parallel_size must be 1.")
    os.environ["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    keys = [
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "kv_cache_memory_bytes",
        "enable_chunked_prefill",
        "compilation_config",
    ]
    return LLM(
        model=str(Path(policy["model_name_or_path"]).expanduser()),
        dtype=policy["dtype"],
        trust_remote_code=policy.get("trust_remote_code", False),
        seed=seed,
        tensor_parallel_size=1,
        enforce_eager=False,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=max_lora_rank,
        enable_sleep_mode=sleep,
        **{key: engine[key] for key in keys if key in engine},
    )


def evaluation_prompts(tokenizer, questions, *, enable_thinking, max_prompt_length, template=MATH_PROMPT):
    prompts = [
        apply_generation_chat_template(
            tokenizer,
            [{"role": "user", "content": render_prompt_from_record(template, {"question": question})}],
            enable_thinking=enable_thinking,
        )
        for question in questions
    ]
    if any(
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > max_prompt_length
        for prompt in prompts
    ):
        raise ValueError("An evaluation prompt exceeds max_prompt_length; questions are never truncated.")
    return prompts
