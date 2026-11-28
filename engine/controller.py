# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Coordinate global rollout batches, optimizer updates, and evaluation boundaries."""

import argparse
import hashlib
import json
import multiprocessing as mp
import queue
import random
import uuid

import torch

from engine.actor import actor_worker
from engine.learner import learner_worker
from utils.checkpoint import adapter_root, latest_checkpoint, prune, signature, write_json
from utils.config import load_merged_config, output_dir, validate_config
from utils.eval import compute_metrics, evaluation_batch_limits, load_dataset_records
from utils.process import stop_workers
from utils.scheduling import question_shards
from utils.swanlab_logger import SwanLabLogger


class Controller:
    def __init__(self, config):
        self.config = config
        self.plan = validate_config(config)
        self.run_dir = output_dir(config)
        self.records = load_dataset_records(config["controller"]["data"]["train"])
        config["_data_signature"] = hashlib.sha256(
            json.dumps(self.records, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        self.order = list(range(len(self.records)))
        random.Random(config["run"]["seed"]).shuffle(self.order)
        self.history, self.evaluations = [], []
        self.completed = 0
        self.workers, self.actor_queues, self.learner_queues = [], {}, []
        self.logger = SwanLabLogger(config, self.run_dir)

    def _restore(self):
        latest = latest_checkpoint(self.run_dir)
        summary = self.run_dir / "training_summary.json"
        if summary.exists():
            saved = json.loads(summary.read_text())
            self.history, self.evaluations = saved["train"], saved["evaluations"]
        confirmed = self.history[-1]["global_step"] if self.history else 0
        if not latest:
            if confirmed:
                raise ValueError("Saved history has no resumable adapter checkpoint.")
            return
        state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=False)
        if state["signature"] != signature(self.config) or state["step"] < confirmed:
            raise ValueError("Checkpoint does not match this run or its saved history.")
        for step in range(confirmed + 1, state["step"] + 1):
            saved = torch.load(
                adapter_root(self.run_dir) / f"step_{step}/trainer_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.history.append(saved["result"])
        self.completed = state["step"]
        if self.completed > self.config["controller"]["max_steps"]:
            raise ValueError("max_steps is smaller than the restored training step.")
        print(f"[Controller] Resumed at step {self.completed}.", flush=True)

    def _receive(self):
        while True:
            try:
                event = self.results.get(timeout=1)
            except queue.Empty:
                dead = [process.name for process, _ in self.workers if process.exitcode is not None]
                if dead:
                    raise RuntimeError(f"Workers exited unexpectedly: {dead}")
                continue
            if event["type"] == "error":
                raise RuntimeError(f"{event['role']} {event['index']} failed:\n{event['error']}")
            return event

    def _start(self):
        context = mp.get_context("spawn")
        self.results = context.Queue()
        rendezvous = f"file://{self.run_dir}/.distributed-{uuid.uuid4().hex}"

        def start(target, name, args):
            commands = context.Queue()
            process = context.Process(target=target, name=name, args=(*args, commands, self.results))
            process.start()
            self.workers.append((process, commands))
            return commands

        for rank, gpu in enumerate(self.plan.learner_gpu_ids):
            self.learner_queues.append(
                start(learner_worker, f"learner-{rank}", (self.config, rank, gpu, rendezvous))
            )
        for _ in self.learner_queues:
            if self._receive()["type"] != "ready":
                raise RuntimeError("Expected Learner startup acknowledgement.")
        for gpu in self.plan.actor_gpu_ids:
            self.actor_queues[gpu] = start(actor_worker, f"actor-{gpu}", (self.config, gpu))
        for _ in self.actor_queues:
            if self._receive()["type"] != "ready":
                raise RuntimeError("Expected Actor startup acknowledgement.")

    def _records_for_batch(self, step):
        size = self.config["controller"]["train_prompt_batch_size"]
        return [
            self.records[self.order[((step - 1) * size + offset) % len(self.order)]] for offset in range(size)
        ]

    def _dispatch(self, steps, pending):
        jobs = {gpu: [] for gpu in self.actor_queues}
        for step in steps:
            records = self._records_for_batch(step)
            shards = list(question_shards(len(records), self.plan.actor_gpu_ids))
            pending[step] = {
                "records": records,
                "parts": {},
                "gpus": {gpu for gpu, _, _ in shards},
                "version": self.completed,
                "sent_to_learner": False,
            }
            for gpu, start, stop in shards:
                jobs[gpu].append({"id": step, "start": start, "records": records[start:stop]})
        for gpu, batch in jobs.items():
            if batch:
                self.actor_queues[gpu].put({"type": "rollout", "jobs": batch, "version": self.completed})
        print(f"[Controller] Dispatched {len(steps)} batch(es); {len(pending)} in flight.", flush=True)

    @staticmethod
    def _signals(step, batch):
        trajectories = [row for gpu in sorted(batch["parts"]) for row in batch["parts"][gpu]["trajectories"]]
        trajectories.sort(key=lambda row: row["question_index"])
        records = batch["records"]
        return {
            "batch_id": f"train-{step:06d}",
            "records": records,
            "questions": [row["question"] for row in records],
            "answers": [row["answer"] for row in records],
            "actor_metrics": {"lora_step": batch["version"], "gpu_count": len(batch["gpus"])},
            "traj": {
                "prompt_indices": torch.tensor([row["question_index"] for row in trajectories]),
                "prompt_ids": [row["prompt_ids"] for row in trajectories],
                "response_ids": [row["response_ids"] for row in trajectories],
                "responses": [row["response"] for row in trajectories],
                "response_truncated": torch.tensor([row["truncated"] for row in trajectories]),
            },
        }

    def _train_until(self, boundary):
        pending, issued, next_to_learn = {}, self.completed, self.completed + 1
        while self.completed < boundary:
            available = min(self.plan.max_inflight_batches - len(pending), boundary - issued)
            if available:
                self._dispatch(list(range(issued + 1, issued + available + 1)), pending)
                issued += available
            event = self._receive()
            if event["type"] == "actor_result":
                batch = pending[event["id"]]
                batch["parts"][event["gpu"]] = event
                while next_to_learn in pending:
                    batch = pending[next_to_learn]
                    if set(batch["parts"]) != batch["gpus"]:
                        break
                    if not batch["sent_to_learner"]:
                        signals = self._signals(next_to_learn, batch)
                        for commands in self.learner_queues:
                            commands.put({"type": "train", "signals": signals})
                        batch["sent_to_learner"] = True
                    next_to_learn += 1
            elif event["type"] == "learner_result":
                result = event["result"]
                if result["global_step"] != self.completed + 1:
                    raise RuntimeError("Learner updates must commit in batch order.")
                self.completed += 1
                del pending[self.completed]
                self.history.append(result)
                self._save_summary()
                self.logger.log(result["metrics"], self.completed, self.config["algorithm"]["algo_name"])
                leases = [
                    batch["version"] for batch in pending.values() if set(batch["parts"]) != batch["gpus"]
                ]
                prune(self.run_dir, self.config["learner"]["checkpoint"]["max_keep"], leases, self.completed)
                print(
                    f"[Controller] Completed {self.completed}/{self.config['controller']['max_steps']}, loss={result['metrics']['loss']:.6f}.",
                    flush=True,
                )
            else:
                raise RuntimeError(f"Unexpected training event: {event['type']}")

    def _evaluate(self):
        options = self.config["actor"]["evaluation"]
        if not options["enabled"]:
            return
        raw = self.config["controller"]["data"]["eval"]
        datasets = raw if isinstance(raw, list) else [raw]
        _, _, width = evaluation_batch_limits(options)
        for dataset in datasets:
            records = load_dataset_records(dataset)[: options.get("max_examples")]
            waiting, trajectories, offset = {}, [], 0
            while offset < len(records) or waiting:
                for gpu, commands in self.actor_queues.items():
                    if gpu in waiting or offset >= len(records):
                        continue
                    stop = min(offset + width, len(records))
                    job = {
                        "id": f"eval-{dataset['name']}-{offset}",
                        "start": offset,
                        "records": records[offset:stop],
                    }
                    waiting[gpu] = job["id"]
                    commands.put({"type": "evaluate", "jobs": [job], "version": self.completed})
                    offset = stop
                event = self._receive()
                if event["type"] != "actor_result" or waiting.pop(event["gpu"]) != event["id"]:
                    raise RuntimeError("Unexpected evaluation result.")
                trajectories.extend(event["trajectories"])
            metrics = compute_metrics(records, trajectories)
            self.evaluations.append({"step": self.completed, "dataset": dataset["name"], "metrics": metrics})
            self.logger.log(metrics, self.completed, f"evaluation/{dataset['name']}")
            write_json(
                self.run_dir / f"evaluation/{dataset['name']}-{self.completed}.json",
                {"metrics": metrics, **({"trajectories": trajectories} if options["save_rollouts"] else {})},
            )
            self._save_summary()
            print(f"[Controller] Evaluation step {self.completed}: {dataset['name']} {metrics}", flush=True)

    def _save_summary(self):
        write_json(
            self.run_dir / "training_summary.json",
            {"completed_steps": self.completed, "train": self.history, "evaluations": self.evaluations},
        )

    def run(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._restore()
        failed = True
        try:
            self.logger.start()
            self._start()
            if self.config["actor"]["evaluation"]["before_training"] and self.completed == 0:
                self._evaluate()
            maximum = self.config["controller"]["max_steps"]
            interval = self.config["eval_interval"] if self.config["actor"]["evaluation"]["enabled"] else 0
            while self.completed < maximum:
                boundary = min(maximum, (self.completed // interval + 1) * interval) if interval else maximum
                self._train_until(boundary)
                if interval and self.completed % interval == 0:
                    self._evaluate()
            write_json(self.run_dir / "run_complete.json", {"completed_steps": self.completed})
            failed = False
        finally:
            stop_workers(self.workers)
            self.logger.finish(failed)
            if hasattr(self, "results"):
                self.results.cancel_join_thread()
                self.results.close()


def main():
    parser = argparse.ArgumentParser(description="Train TRA or FKL from a YAML configuration.")
    parser.add_argument("--config", required=True)
    Controller(load_merged_config(parser.parse_args().config)).run()


if __name__ == "__main__":
    main()
