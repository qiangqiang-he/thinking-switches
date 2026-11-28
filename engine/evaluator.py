# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Offline dataset evaluation of a local base model with an optional LoRA adapter."""

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import re
from contextlib import ExitStack
from pathlib import Path
from string import Formatter

from utils import prompts as templates
from utils.answer_verifier import verify_response_answer
from utils.checkpoint import write_json
from utils.config import ROOT, load_merged_config, positive_int
from utils.eval import load_dataset_records, metrics_from_counts
from utils.inference import create_engine, evaluation_prompts
from utils.process import stop_workers, worker_scope


def rollout_batches(count, k):
    """Partition every (question, reply) pair into calls of at most 64 rollouts."""
    batch, used = [], 0
    for question in range(count):
        offset = 0
        while offset < k:
            size = min(k - offset, 64 - used)
            batch.append({"question_index": question, "offset": offset, "n": size})
            used, offset = used + size, offset + size
            if used == 64:
                yield batch
                batch, used = [], 0
    if batch:
        yield batch


def response_seed(seed, dataset, question, offset):
    identity = json.dumps([seed, dataset, question, offset]).encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:4], "big") % (2**31)


def evaluation_worker(config, gpu, commands, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    with worker_scope("evaluation", gpu, results):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        llm = None
        try:
            model = config["model"]
            llm = create_engine(
                {
                    "model_name_or_path": model["base_model_path"],
                    "dtype": model["dtype"],
                    "trust_remote_code": model["trust_remote_code"],
                },
                config["engine"],
                seed=config["run"]["seed"],
                max_lora_rank=model["max_lora_rank"],
            )
            tokenizer = llm.get_tokenizer()
            adapter = LoRARequest("offline", 1, model["lora_path"]) if model["lora_path"] else None
            results.put({"type": "ready", "gpu": gpu})
            while True:
                job = commands.get()
                if job["type"] == "stop":
                    break
                rendered = evaluation_prompts(
                    tokenizer,
                    [row["question"] for row in job["groups"]],
                    enable_thinking=config["prompt"]["enable_thinking"],
                    max_prompt_length=config["prompt"]["max_length"],
                    template=config["prompt"]["template"],
                )
                sampling = dict(config["generation"])
                sampling["max_tokens"] = sampling.pop("max_response_length")
                parameters = [
                    SamplingParams(**sampling, n=row["n"], seed=row["seed"]) for row in job["groups"]
                ]
                outputs = llm.generate(rendered, parameters, lora_request=adapter, use_tqdm=False)
                replies = []
                for output, group in zip(outputs, job["groups"], strict=True):
                    if len(output.outputs) != group["n"]:
                        raise RuntimeError("The engine returned an unexpected number of replies.")
                    for offset, reply in enumerate(output.outputs):
                        replies.append(
                            {
                                "question_index": group["question_index"],
                                "sample_index": group["offset"] + offset,
                                "response": reply.text,
                                "response_tokens": len(reply.token_ids),
                                "truncated": reply.finish_reason == "length",
                            }
                        )
                results.put({"type": "result", "gpu": gpu, "id": job["id"], "replies": replies})
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()


class OfflineEvaluator:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        config = self.config
        model, engine, prompt = config["model"], config["engine"], config["prompt"]
        for name in ["base_model_path", "lora_path"]:
            if model.get(name):
                path = (ROOT / Path(model[name]).expanduser()).resolve()
                if not path.is_dir():
                    raise ValueError(f"model.{name} must be an existing local directory: {path}")
                model[name] = str(path)
        if not model.get("base_model_path"):
            raise ValueError("model.base_model_path is required.")
        positive_int(model["max_lora_rank"], "model.max_lora_rank")
        if model.get("lora_path"):
            adapter = Path(model["lora_path"])
            metadata = json.loads((adapter / "adapter_config.json").read_text())
            if metadata.get("peft_type") != "LORA" or metadata["r"] > model["max_lora_rank"]:
                raise ValueError("The adapter must be LoRA and fit model.max_lora_rank.")
            if not any(
                (adapter / name).is_file() for name in ["adapter_model.safetensors", "adapter_model.bin"]
            ):
                raise ValueError("The adapter directory contains no adapter weights.")
        ids = engine["gpu_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(gpu) is not int or gpu < 0 for gpu in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("engine.gpu_ids must contain distinct nonnegative GPU IDs.")
        if engine.get("enforce_eager", False) is not False or engine.get("tensor_parallel_size", 1) != 1:
            raise ValueError("Evaluation requires CUDA Graph and one engine replica per GPU.")
        if not 0 < engine["gpu_memory_utilization"] < 1:
            raise ValueError("gpu_memory_utilization must be in (0,1).")
        positive_int(prompt["max_length"], "prompt.max_length")
        generation = config["generation"]
        positive_int(generation["max_response_length"], "generation.max_response_length")
        if engine["max_model_len"] < prompt["max_length"] + generation["max_response_length"]:
            raise ValueError("max_model_len must cover both prompt and response limits.")
        if any(key in generation for key in ["n", "seed", "max_tokens"]):
            raise ValueError("Use datasets.k, run.seed, and generation.max_response_length.")
        if (
            not math.isfinite(generation["temperature"])
            or generation["temperature"] < 0
            or not 0 < generation["top_p"] <= 1
        ):
            raise ValueError("temperature must be finite and nonnegative; top_p must be in (0,1].")
        if type(config["run"]["seed"]) is not int or not 0 <= config["run"]["seed"] < 2**32:
            raise ValueError("run.seed must be an integer in [0, 2**32).")
        if type(prompt["enable_thinking"]) is not bool:
            raise ValueError("prompt.enable_thinking must be boolean.")
        prompt["template"] = getattr(templates, prompt["template"], prompt["template"])
        if not isinstance(prompt["template"], str) or {
            field for _, field, _, _ in Formatter().parse(prompt["template"]) if field is not None
        } != {"question"}:
            raise ValueError("Evaluation prompts must contain only the question field.")
        self.output = (ROOT / Path(config["run"]["output_dir"]).expanduser()).resolve()
        self.datasets = []
        names = set()
        for dataset in config["datasets"]:
            name, k = dataset["name"], positive_int(dataset["k"], "datasets.k")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in names:
                raise ValueError("Dataset names must be unique filename-safe labels.")
            names.add(name)
            records = load_dataset_records(dataset)
            if dataset.get("max_examples") is not None:
                records = records[: positive_int(dataset["max_examples"], "datasets.max_examples")]
            self.datasets.append(
                {
                    "name": name,
                    "k": k,
                    "records": records,
                    "attempts": [0] * len(records),
                    "correct": [0] * len(records),
                    "tokens": 0,
                    "truncated": 0,
                }
            )
        if not self.datasets:
            raise ValueError("At least one evaluation dataset is required.")

    def _jobs(self):
        index = 0
        for dataset in self.datasets:
            for groups in rollout_batches(len(dataset["records"]), dataset["k"]):
                for group in groups:
                    group["question"] = dataset["records"][group["question_index"]]["question"]
                    group["seed"] = response_seed(
                        self.config["run"]["seed"], dataset["name"], group["question_index"], group["offset"]
                    )
                yield {"type": "evaluate", "id": index, "dataset": dataset["name"], "groups": groups}
                index += 1

    def _receive(self):
        while True:
            try:
                event = self.results.get(timeout=1)
            except queue.Empty:
                if any(process.exitcode is not None for process, _ in self.workers):
                    raise RuntimeError("An evaluation worker exited unexpectedly.")
                continue
            if event["type"] == "error":
                raise RuntimeError(event["error"])
            return event

    def run(self):
        if (self.output / "summary.json").exists():
            raise FileExistsError("Evaluation output already exists; choose a fresh run.output_dir.")
        self.output.mkdir(parents=True, exist_ok=True)
        workers, self.workers = [], []
        context = mp.get_context("spawn")
        self.results = context.Queue()
        try:
            with ExitStack() as stack:
                files = {
                    row["name"]: stack.enter_context(
                        (self.output / f"{row['name']}.jsonl").open("x", encoding="utf-8")
                    )
                    for row in self.datasets
                }
                write_json(self.output / "config.json", self.config)
                jobs = iter(self._jobs())
                count = sum(math.ceil(len(row["records"]) * row["k"] / 64) for row in self.datasets)
                for gpu in self.config["engine"]["gpu_ids"][:count]:
                    commands = context.Queue()
                    process = context.Process(
                        target=evaluation_worker, args=(self.config, gpu, commands, self.results)
                    )
                    process.start()
                    self.workers.append((process, commands))
                    workers.append((gpu, commands))
                for _ in workers:
                    if self._receive()["type"] != "ready":
                        raise RuntimeError("Expected evaluation worker startup acknowledgement.")
                pending = {}
                by_name = {row["name"]: row for row in self.datasets}
                exhausted = False
                while pending or not exhausted:
                    for gpu, commands in workers:
                        if gpu not in pending and not exhausted:
                            job = next(jobs, None)
                            if job is None:
                                exhausted = True
                            else:
                                pending[gpu] = job
                                commands.put(job)
                    if not pending:
                        break
                    event = self._receive()
                    job = pending.pop(event["gpu"])
                    if event["type"] != "result" or event["id"] != job["id"]:
                        raise RuntimeError("Unexpected offline evaluation result.")
                    dataset = by_name[job["dataset"]]
                    expected = sum(group["n"] for group in job["groups"])
                    if len(event["replies"]) != expected:
                        raise RuntimeError("Incomplete offline evaluation batch.")
                    for reply in event["replies"]:
                        question = reply["question_index"]
                        record = dataset["records"][question]
                        correct = bool(verify_response_answer(reply["response"], record["answer"]))
                        dataset["attempts"][question] += 1
                        dataset["correct"][question] += correct
                        dataset["tokens"] += reply["response_tokens"]
                        dataset["truncated"] += reply["truncated"]
                        files[dataset["name"]].write(
                            json.dumps(
                                {
                                    **reply,
                                    "question": record["question"],
                                    "answer": record["answer"],
                                    "correct": correct,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    files[dataset["name"]].flush()
                    print(
                        f"[Evaluation] {dataset['name']}: {sum(dataset['attempts'])}/{len(dataset['records']) * dataset['k']} replies.",
                        flush=True,
                    )
                summary = {}
                for dataset in self.datasets:
                    if any(attempts != dataset["k"] for attempts in dataset["attempts"]):
                        raise RuntimeError("Every question must have exactly k replies.")
                    metrics = metrics_from_counts(
                        dataset["attempts"], dataset["correct"], dataset["tokens"], dataset["truncated"]
                    )
                    metrics["avg_at_k"], metrics["pass_at_k"] = (
                        metrics.pop("accuracy"),
                        metrics.pop("pass_at_n"),
                    )
                    summary[dataset["name"]] = {
                        "k": dataset["k"],
                        "question_count": len(dataset["records"]),
                        **metrics,
                    }
                write_json(self.output / "summary.json", summary)
                print(json.dumps(summary, indent=2), flush=True)
                return summary
        finally:
            stop_workers(self.workers)
            self.results.cancel_join_thread()
            self.results.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a local base model and optional LoRA adapter.")
    parser.add_argument("--config", required=True)
    OfflineEvaluator(load_merged_config(parser.parse_args().config)).run()


if __name__ == "__main__":
    main()
