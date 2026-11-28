# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Atomic adapter publication and resumable LoRA optimizer state."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def adapter_root(run_dir):
    return Path(run_dir) / "tmp/_tmp_lora"


def latest_checkpoint(run_dir):
    root = adapter_root(run_dir)
    candidates = [
        path
        for path in root.glob("step_*")
        if path.name[5:].isdigit() and (path / "trainer_state.pt").is_file()
    ]
    return max(candidates, key=lambda path: int(path.name[5:]), default=None)


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(item) for item in value)
    return value


def signature(config):
    policy = dict(config["run"]["policy"])
    policy["model_name_or_path"] = Path(policy["model_name_or_path"]).name
    value = [
        policy,
        config["learner"]["optimizer"],
        config["controller"]["train_prompt_batch_size"],
        config["algorithm"]["training_sampling"],
        config.get("_data_signature"),
    ]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def publish(learner, result, rng):
    root = adapter_root(learner.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"step_{learner.global_step}"
    temporary = root / f"step_{learner.global_step}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    adapter = temporary / "adapter_lora"
    learner.model.save_pretrained(adapter)
    learner.tokenizer.save_pretrained(adapter)
    torch.save(
        {
            "step": learner.global_step,
            "optimizer": cpu_state(learner.optimizer.state_dict()),
            "algorithm": learner.plugin.training_state_dict(),
            "rng": rng,
            "result": result,
            "signature": signature(learner.config),
        },
        temporary / "trainer_state.pt",
    )
    if target.exists():
        raise FileExistsError(f"Checkpoint already exists: {target}")
    os.replace(temporary, target)
    return str(target / "adapter_lora")


def prune(run_dir, keep, leases=(), committed=0):
    root = adapter_root(run_dir)
    paths = sorted((p for p in root.glob("step_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))
    protected = (
        set(leases)
        | {int(path.name[5:]) for path in paths[-keep:]}
        | {int(path.name[5:]) for path in paths if int(path.name[5:]) > committed}
    )
    for path in paths:
        if int(path.name[5:]) not in protected:
            shutil.rmtree(path)
