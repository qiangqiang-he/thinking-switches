# Copyright 2026 QiangQiang He <qqh@smail.nju.edu.cn>
# SPDX-License-Identifier: Apache-2.0
"""Task and privileged context templates."""

from collections.abc import Mapping

MATH_PROMPT = (
    "Problem: {question}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
)
ANSWER_PROMPT = "{student_prompt}\n\nThe answer is: {answer}"


def render_prompt_from_record(template: str, record: Mapping[str, object], /) -> str:
    try:
        return template.format_map(record)
    except KeyError as error:
        raise ValueError(f"Missing prompt variable {error.args[0]!r}.") from error


def render_prompt(template: str, /, **variables: str) -> str:
    return render_prompt_from_record(template, variables)


__all__ = ["MATH_PROMPT", "ANSWER_PROMPT", "render_prompt_from_record", "render_prompt"]
