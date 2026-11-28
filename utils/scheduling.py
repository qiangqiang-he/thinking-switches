# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Global batches on disjoint or time-shared Actor/Learner GPU sets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulingPlan:
    actor_gpu_ids: tuple
    learner_gpu_ids: tuple
    max_inflight_batches: int
    shared: bool

    @property
    def actor_batches_per_wave(self):
        return self.max_inflight_batches


def resolve_scheduling(config):
    placements = []
    for role in ["actor", "learner"]:
        ids = config[role]["gpu_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"{role}.gpu_ids must contain distinct nonnegative GPU IDs.")
        placements.append(tuple(ids))
    actor, learner = placements
    shared = set(actor) == set(learner)
    if set(actor) & set(learner) and not shared:
        raise ValueError("Actor and Learner GPU sets must be identical or disjoint.")
    inflight = config["controller"]["max_inflight_batches"]
    if type(inflight) is not int or inflight != (1 if shared else 4):
        raise ValueError("Use one in-flight batch for colocated mode and four for async mode.")
    return SchedulingPlan(actor, learner, inflight, shared)


def question_shards(count, gpu_ids):
    active = min(count, len(gpu_ids))
    start = 0
    for offset, gpu in enumerate(gpu_ids[:active]):
        stop = start + count // active + (offset < count % active)
        yield gpu, start, stop
        start = stop
