# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Dataset loading and answer-level evaluation metrics."""

import json
from pathlib import Path

from utils.answer_verifier import verify_response_answer
from utils.config import ROOT

MAX_EVALUATION_ROLLOUTS_PER_BATCH = 64


def load_dataset_records(config):
    path = ROOT / Path(config["path"]).expanduser()
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset must be a non-empty JSON list or JSONL file.")
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("question"), str)
            or not record["question"].strip()
        ):
            raise ValueError("Every dataset record needs a non-empty question.")
        if record.get("answer") is None or not str(record["answer"]).strip():
            raise ValueError("Every dataset record needs an answer.")
    return records


def evaluation_batch_limits(config):
    batch, replies = config.get("rollouts_per_batch", 64), config.get("rollouts_per_prompt", 8)
    if (
        type(batch) is not int
        or not 1 <= batch <= 64
        or type(replies) is not int
        or not 1 <= replies <= batch
    ):
        raise ValueError("Evaluation requires at most 64 rollouts per call and positive replies per prompt.")
    return batch, replies, batch // replies


def compute_metrics(records, trajectories):
    groups = [[] for _ in records]
    for trajectory in trajectories:
        index = trajectory["question_index"]
        correct = verify_response_answer(trajectory["response"], records[index]["answer"])
        groups[index].append(bool(correct))
    return metrics_from_counts(
        [len(group) for group in groups],
        [sum(group) for group in groups],
        sum(len(row["response_ids"]) for row in trajectories),
        sum(row.get("truncated", False) for row in trajectories),
    )


def metrics_from_counts(attempts, correct, response_tokens, truncated):
    if not attempts or len(attempts) != len(correct) or any(count < 1 for count in attempts):
        raise ValueError("Every evaluated question must have at least one response.")
    return {
        "accuracy": sum(hits / count for hits, count in zip(correct, attempts, strict=True)) / len(attempts),
        "pass_at_n": sum(hits > 0 for hits in correct) / len(correct),
        "response_count": sum(attempts),
        "avg_response_length": response_tokens / sum(attempts),
        "truncation_rate": truncated / sum(attempts),
    }
