# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""LoRA-only optimization with a frozen privileged reference on each rank."""

import gc
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from algorithm_plugins import plugin_factory_from_config
from algorithm_plugins.algorithm_base import ObjectiveResult
from utils.checkpoint import latest_checkpoint, publish, signature
from utils.config import output_dir
from utils.process import worker_scope
from utils.scheduling import resolve_scheduling


class Learner:
    def __init__(self, config, *, plugin=None, device="cpu", rank=0, world_size=1):
        self.config, self.rank, self.world_size = config, rank, world_size
        self.device, self.run_dir = torch.device(device), output_dir(config)
        self.plugin = plugin
        self.model = self.tokenizer = self.optimizer = None
        self.global_step, self._initialized = 0, False
        if config["run"]["policy"]["lora"].get("enabled") is not True:
            raise ValueError("Training requires LoRA and a frozen base model.")

    def initialize(self):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        policy = self.config["run"]["policy"]
        random.seed(self.config["run"]["seed"])
        torch.manual_seed(self.config["run"]["seed"])
        dtype = getattr(torch, policy["dtype"])
        model_path = os.path.expanduser(policy["model_name_or_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=policy.get("trust_remote_code", False)
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=policy.get("trust_remote_code", False),
            attn_implementation="sdpa",
        )
        saved = latest_checkpoint(self.run_dir)
        lora = policy["lora"]
        if saved:
            self.model = PeftModel.from_pretrained(base, saved / "adapter_lora", is_trainable=True)
        else:
            self.model = get_peft_model(
                base,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=lora["rank"],
                    lora_alpha=lora["alpha"],
                    lora_dropout=lora["dropout"],
                    target_modules=lora["target_modules"],
                ),
            )
        self.model.config.use_cache = False
        if self.config["learner"]["execution"]["gradient_checkpointing"]:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        self.model.to(self.device)
        parameters = [value for name, value in self.model.named_parameters() if "lora_" in name]
        if not parameters or any(
            value.requires_grad for name, value in self.model.named_parameters() if "lora_" not in name
        ):
            raise RuntimeError("Only LoRA adapter parameters may be trainable.")
        options = dict(self.config["learner"]["optimizer"])
        if options.pop("type") != "adamw":
            raise ValueError("The supported optimizer is AdamW.")
        self.optimizer = torch.optim.AdamW(parameters, **options)
        self.plugin = plugin_factory_from_config(self.config)(self.tokenizer)
        if saved:
            state = torch.load(saved / "trainer_state.pt", map_location="cpu", weights_only=False)
            if state["signature"] != signature(self.config):
                raise ValueError("Checkpoint model, optimizer, sampling, or training data settings changed.")
            self.global_step = state["step"]
            self.plugin.load_training_state_dict(state["algorithm"], step=self.global_step)
            self.optimizer.load_state_dict(state["optimizer"])
            rng = state["rng"][self.rank % len(state["rng"])]
            torch.set_rng_state(rng["cpu"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(rng["cuda"])
        self._initialized = True
        self.release()

    def activate(self):
        self.model.to(self.device)

    def _optimizer_state_to(self, device):
        for state in self.optimizer.state.values():
            for name, value in state.items():
                if name != "step" and isinstance(value, torch.Tensor):
                    state[name] = value.to(device)

    def release(self):
        if self.config["learner"]["execution"].get("optimizer_state_offload", False):
            self._optimizer_state_to("cpu")
        if self.device.type != "cuda" or not resolve_scheduling(self.config).shared:
            return
        for value in self.model.parameters():
            if not value.requires_grad:
                value.data = value.data.cpu()
        for value in self.model.buffers():
            value.data = value.data.cpu()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

    def _score(self, prompt, response, teacher_prompt):
        response = torch.as_tensor(response, dtype=torch.long, device=self.device).unsqueeze(0)

        def encode(text):
            return torch.tensor(
                self.tokenizer(text, add_special_tokens=False)["input_ids"], device=self.device
            ).unsqueeze(0)

        def hidden(prompt_ids):
            ids = torch.cat([prompt_ids, response], dim=1)
            if ids.shape[1] > self.config["learner"]["max_sequence_length"]:
                raise ValueError("A rollout exceeds learner.max_sequence_length.")
            output = self.model.get_base_model().model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True
            )
            return output.last_hidden_state[:, prompt_ids.shape[1] - 1 : -1]

        teacher_ids = encode(teacher_prompt)
        self.model.eval()
        with self.model.disable_adapter(), torch.no_grad():
            teacher_hidden = hidden(teacher_ids).detach()
        self.model.train()
        offload = self.config["learner"]["execution"].get("activation_offload", False)
        storage = (
            torch.autograd.graph.save_on_cpu(pin_memory=self.device.type == "cuda") if offload else nullcontext()
        )
        with storage:
            student_hidden = hidden(torch.as_tensor(prompt, device=self.device).unsqueeze(0))
        head = self.model.get_output_embeddings()
        metadata = {}

        def loss(student, teacher):
            batch = {"response_mask": torch.ones(student.shape[:2], dtype=torch.bool, device=self.device)}
            with self.model.disable_adapter(), torch.no_grad():
                teacher_logits = head(teacher)
            result = self.plugin.compute_objective(batch, head(student), teacher_logits)
            metadata.update(metrics=result.metrics, update=result.requires_optimizer_step)
            return result.objective

        objective, metrics, update = 0.0, {}, False
        # Keep vocabulary-sized intermediates bounded without changing token weighting.
        for student, teacher in zip(
            student_hidden.split(256, dim=1), teacher_hidden.split(256, dim=1), strict=True
        ):
            weight = student.shape[1] / response.numel()
            objective = objective + checkpoint(loss, student, teacher, use_reentrant=False) * weight
            for name, value in metadata["metrics"].items():
                metrics[name] = metrics.get(name, 0.0) + value * weight
            update = update or metadata["update"]
        return ObjectiveResult(
            objective, metrics, response.numel(), requires_optimizer_step=update
        )

    def process_training_batch(self, signals):
        started = time.monotonic()
        self.activate()
        trajectory = signals["traj"]
        teacher_prompts = self.plugin.collect_learner_signals(signals)["teacher_prompts"]
        total_tokens = sum(len(row) for row in trajectory["response_ids"])
        if not total_tokens:
            raise ValueError("A training batch must contain response tokens.")
        self.optimizer.zero_grad(set_to_none=True)
        sums = {}
        local_update = 0
        if self.device.type == "cuda":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            attention = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        else:
            attention = nullcontext()
        with attention:
            for index in range(self.rank, len(teacher_prompts), self.world_size):
                result = self._score(
                    trajectory["prompt_ids"][index], trajectory["response_ids"][index], teacher_prompts[index]
                )
                count = result.valid_token_count
                if not torch.isfinite(result.objective):
                    raise FloatingPointError("The training objective is not finite.")
                if result.requires_optimizer_step:
                    (-result.objective * (count / total_tokens)).backward()
                    local_update = 1
                for name, value in {**result.metrics, "loss": -result.objective.detach()}.items():
                    sums[name] = sums.get(name, 0.0) + float(value) * count
        distributed = self.world_size > 1
        parameters = [value for value in self.model.parameters() if value.requires_grad]
        update = torch.tensor(local_update, device=self.device)
        if distributed:
            dist.all_reduce(update, op=dist.ReduceOp.MAX)
            for value in parameters:
                if value.grad is None:
                    value.grad = torch.zeros_like(value)
                dist.all_reduce(value.grad, op=dist.ReduceOp.SUM)
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                parameters, self.config["learner"]["execution"]["clip_grad_norm"] or math.inf
            )
        )
        if not math.isfinite(norm):
            raise FloatingPointError("The LoRA gradient is not finite.")
        if update.item():
            if self.config["learner"]["execution"].get("optimizer_state_offload", False):
                self._optimizer_state_to(self.device)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        stats = [None] * self.world_size
        rng = {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
        }
        if distributed:
            dist.all_gather_object(stats, {"sums": sums, "rng": rng})
        else:
            stats[0] = {"sums": sums, "rng": rng}
        result = None
        if self.rank == 0:
            keys = set().union(*(item["sums"] for item in stats))
            metrics = {key: sum(item["sums"].get(key, 0) for item in stats) / total_tokens for key in keys}
            result = {
                "global_step": self.global_step,
                "batch_id": signals["batch_id"],
                "metrics": metrics,
                "learner_metrics": {
                    "optimizer_steps": int(update.item()),
                    "train_rollouts": len(teacher_prompts),
                    "grad_norm": norm,
                    "loss": metrics["loss"],
                    "seconds": time.monotonic() - started,
                },
                "actor_metrics": signals.get("actor_metrics", {}),
            }
            result["lora_path"] = publish(self, result, [item["rng"] for item in stats])
        self.release()
        if distributed:
            dist.barrier()
        return result


def learner_worker(config, rank, gpu_id, rendezvous, commands, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    with worker_scope("learner", rank, results):
        torch.cuda.set_device(0)
        world = len(config["learner"]["gpu_ids"])
        learner = Learner(config, device="cuda:0", rank=rank, world_size=world)
        try:
            if world > 1:
                dist.init_process_group(
                    "nccl",
                    init_method=rendezvous,
                    rank=rank,
                    world_size=world,
                    timeout=timedelta(minutes=10),
                    device_id=torch.device("cuda:0"),
                )
            learner.initialize()
            results.put({"type": "ready", "role": "learner", "index": rank})
            while True:
                command = commands.get()
                if command["type"] == "stop":
                    break
                result = learner.process_training_batch(command["signals"])
                if rank == 0:
                    results.put({"type": "learner_result", "result": result})
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
