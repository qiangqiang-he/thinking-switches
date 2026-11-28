# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""YAML composition and validation for the supported training paths."""

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def load_merged_config(path, _parents=()):
    path = Path(path).expanduser().resolve()
    if path in _parents:
        raise ValueError(f"Circular configuration inheritance: {path}")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    parents = config.pop("extends", [])
    result = {}
    for parent in [parents] if isinstance(parents, str) else parents:
        result = merge(result, load_merged_config(path.parent / parent, (*_parents, path)))
    result = merge(result, config)
    if "THINKING_SWITCHES_MODEL_PATH" in os.environ:
        if "model" in result:
            result["model"]["base_model_path"] = os.environ["THINKING_SWITCHES_MODEL_PATH"]
        else:
            result.setdefault("run", {}).setdefault("policy", {})["model_name_or_path"] = os.environ[
                "THINKING_SWITCHES_MODEL_PATH"
            ]
    return result


def positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer.")
    return value


def output_dir(config):
    return (
        ROOT / Path(config["run"]["storage"]["output_root"]).expanduser() / config["run"]["name"]
    ).resolve()


def validate_config(config):
    from algorithm_plugins.privileged import PRIVILEGE_TYPES
    from utils.eval import evaluation_batch_limits
    from utils.scheduling import resolve_scheduling

    run, algorithm = config["run"], config["algorithm"]
    name = run["name"]
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("run.name must be a single directory name.")
    if (
        algorithm["plugin"] not in {"TRAPlugin", "FKLPlugin"}
        or algorithm.get("privilege", "solution") not in PRIVILEGE_TYPES
    ):
        raise ValueError("Select TRA or FKL and a supported privilege.")
    if algorithm.get("privileged", True) is not True or algorithm.get("teacher_sync_interval", -1) != -1:
        raise ValueError("Both algorithms require the frozen privileged Teacher.")
    if algorithm.get("loss_aggregation", "token") != "token" or algorithm.get("kl_token_clip") is not None:
        raise ValueError("TRA and FKL use unclipped token-averaged objectives.")
    lora = run["policy"]["lora"]
    actor = config["actor"]
    if lora.get("enabled") is not True or actor["lora"].get("enabled") is not True:
        raise ValueError("LoRA must be enabled for both Actor and Learner.")
    positive_int(lora["rank"], "run.policy.lora.rank")
    if actor["lora"]["max_rank"] < lora["rank"]:
        raise ValueError("Actor LoRA capacity must cover the training rank.")
    engine = actor["engine"]
    if engine.get("enforce_eager", False) is not False:
        raise ValueError("enforce_eager must be false; CUDA Graph is required.")
    if engine.get("tensor_parallel_size", 1) != 1:
        raise ValueError("Each Actor owns one GPU; use gpu_ids for data parallelism.")
    if not 0 < engine["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be in (0,1).")
    data = config["controller"]["data"]
    for field in ["activation_offload", "optimizer_state_offload"]:
        if type(config["learner"]["execution"].get(field, False)) is not bool:
            raise ValueError(f"learner.execution.{field} must be a boolean.")
    for key in ["max_prompt_length", "max_response_length"]:
        positive_int(data[key], f"controller.data.{key}")
    positive_int(config["controller"]["max_steps"], "controller.max_steps")
    positive_int(config["controller"]["train_prompt_batch_size"], "controller.train_prompt_batch_size")
    positive_int(algorithm["training_sampling"]["n"], "algorithm.training_sampling.n")
    if algorithm["training_sampling"]["max_tokens"] != data["max_response_length"]:
        raise ValueError("Training sampling and data response limits must agree.")
    if config["learner"]["max_sequence_length"] < data["max_prompt_length"] + data["max_response_length"]:
        raise ValueError("Learner sequence budget must cover prompt and response limits.")
    evaluation = actor["evaluation"]
    if evaluation.get("enabled", True):
        evaluation_batch_limits(evaluation)
        if (
            engine["max_model_len"]
            < data["max_prompt_length"] + evaluation["generation"]["max_response_length"]
        ):
            raise ValueError("Actor context budget must cover prompt and evaluation response limits.")
    return resolve_scheduling(config)
