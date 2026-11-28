# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""vLLM rollout worker with versioned LoRA and CUDA Graph sleep/wake."""

import os
import time

from algorithm_plugins import plugin_factory_from_config
from utils.checkpoint import adapter_root
from utils.config import output_dir
from utils.inference import create_engine, evaluation_prompts
from utils.process import worker_scope
from utils.scheduling import resolve_scheduling


class Actor:
    def __init__(self, config, gpu_id):
        self.config, self.gpu_id = config, gpu_id
        self.shared = resolve_scheduling(config).shared
        self.version, self.sleeping = None, False
        self.llm = None

    def initialize(self):
        config, policy = self.config["actor"], self.config["run"]["policy"]
        self.llm = create_engine(
            policy,
            config["engine"],
            seed=self.config["run"]["seed"],
            max_lora_rank=config["lora"]["max_rank"],
            sleep=self.shared,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.plugin = plugin_factory_from_config(self.config)(self.tokenizer)
        self._sleep()

    def _sleep(self):
        if self.shared:
            self.llm.sleep(level=1)
            self.sleeping = True

    def _adapter(self, version):
        from vllm.lora.request import LoRARequest

        if self.sleeping:
            self.llm.wake_up()
            self.sleeping = False
        if version != self.version:
            if self.version:
                self.llm.llm_engine.remove_lora(self.version)
            self.version = version
            print(f"[Actor GPU {self.gpu_id}] Loaded adapter version {version}.", flush=True)
        if not version:
            return None
        path = adapter_root(output_dir(self.config)) / f"step_{version}/adapter_lora"
        if not (path / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Published adapter is incomplete: {path}")
        return LoRARequest(f"step-{version}", version, str(path))

    def generate(self, command):
        from vllm import SamplingParams

        evaluation = command["type"] == "evaluate"
        prompts, owners = [], []
        for job in command["jobs"]:
            records = job["records"]
            if evaluation:
                rendered = evaluation_prompts(
                    self.tokenizer,
                    [row["question"] for row in records],
                    enable_thinking=self.config["algorithm"].get("enable_thinking", False),
                    max_prompt_length=self.config["controller"]["data"]["max_prompt_length"],
                )
            else:
                rendered = self.plugin.collect_actor_signals(
                    {
                        "questions": [row["question"] for row in records],
                        "answers": [row["answer"] for row in records],
                        "records": records,
                    }
                )["prompts"]
            prompts.extend(rendered)
            owners.extend((job["id"], job["start"] + i) for i in range(len(records)))
        sampling = dict(
            self.config["actor"]["evaluation"]["generation"]
            if evaluation
            else self.config["algorithm"]["training_sampling"]
        )
        if evaluation:
            sampling["max_tokens"] = sampling.pop("max_response_length")
            sampling["n"] = self.config["actor"]["evaluation"]["rollouts_per_prompt"]
            if len(prompts) * sampling["n"] > 64:
                raise ValueError("An evaluation call may contain at most 64 rollouts.")
        started = time.monotonic()
        adapter = self._adapter(command["version"])
        outputs = self.llm.generate(prompts, SamplingParams(**sampling), lora_request=adapter, use_tqdm=False)
        grouped = {job["id"]: [] for job in command["jobs"]}
        for output, (job_id, question_index) in zip(outputs, owners, strict=True):
            for reply in output.outputs:
                grouped[job_id].append(
                    {
                        "question_index": question_index,
                        "prompt_ids": list(output.prompt_token_ids),
                        "response_ids": list(reply.token_ids),
                        "response": reply.text,
                        "truncated": reply.finish_reason == "length",
                    }
                )
        self._sleep()
        print(
            f"[Actor GPU {self.gpu_id}] batches={len(command['jobs'])}, rollouts={sum(map(len, grouped.values()))}, adapter={command['version']}.",
            flush=True,
        )
        return [
            {
                "type": "actor_result",
                "id": job["id"],
                "gpu": self.gpu_id,
                "version": command["version"],
                "trajectories": grouped[job["id"]],
                "seconds": time.monotonic() - started,
            }
            for job in command["jobs"]
        ]

    def close(self):
        if self.llm is not None:
            self.llm.llm_engine.engine_core.shutdown()


def actor_worker(config, gpu_id, commands, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    with worker_scope("actor", gpu_id, results):
        actor = Actor(config, gpu_id)
        try:
            actor.initialize()
            results.put({"type": "ready", "role": "actor", "index": gpu_id})
            while True:
                command = commands.get()
                if command["type"] == "stop":
                    break
                for result in actor.generate(command):
                    results.put(result)
        finally:
            actor.close()
