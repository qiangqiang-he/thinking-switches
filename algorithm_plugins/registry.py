# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Construction of the two supported algorithms."""

from functools import partial

from utils.algorithm_runtime import resolve_algorithm_runtime_config

from .fkl import FKLPlugin
from .tra import TRAPlugin


def plugin_factory_from_config(config):
    if (
        config["run"]["policy"]["lora"].get("enabled") is not True
        or config["actor"]["lora"].get("enabled") is not True
    ):
        raise ValueError("Actor and Learner must both use LoRA.")
    try:
        plugin = {"TRAPlugin": TRAPlugin, "FKLPlugin": FKLPlugin}[config["algorithm"]["plugin"]]
    except KeyError as error:
        raise ValueError("algorithm.plugin must be TRAPlugin or FKLPlugin.") from error
    return partial(plugin.from_runtime_config, runtime=resolve_algorithm_runtime_config(config))
