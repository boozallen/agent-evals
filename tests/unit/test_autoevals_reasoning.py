# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""The autoevals adapters put the judge's rationale in ``Score.reasoning``.

autoevals returns the judge's written reasons in its result's ``metadata["rationale"]``;
its result has no ``rationale`` attribute, so an adapter reading one left
``Score.reasoning`` as ``None`` for every graded case.
"""

from __future__ import annotations

from types import SimpleNamespace

from agent_evals.adapters.scorers.autoevals import (
    _create_autoevals_async_scorer,
    _create_autoevals_scorer,
)
from agent_evals.core.types import ExpectedResult, TaskResult

RATIONALE = "The submitted answer says every light is off, which is the expert answer."


class _JudgeWithRationale:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    def __call__(
        self, output: str, expected: str, **context: object
    ) -> SimpleNamespace:
        return SimpleNamespace(
            score=1.0, metadata={"choice": "C", "rationale": RATIONALE}
        )

    async def eval_async(
        self, output: str, expected: str, **context: object
    ) -> SimpleNamespace:
        return self(output, expected, **context)


class _JudgeWithoutRationale(_JudgeWithRationale):
    def __call__(
        self, output: str, expected: str, **context: object
    ) -> SimpleNamespace:
        return SimpleNamespace(score=0.4, metadata={"choice": "A"})


def _inputs() -> tuple[TaskResult, ExpectedResult]:
    return TaskResult(output="All lights are off."), ExpectedResult(
        expected="None of the rooms have lights on."
    )


def test_sync_adapter_puts_the_rationale_in_reasoning() -> None:
    scorer = _create_autoevals_scorer(_JudgeWithRationale, "Judge", 0.7)
    score = scorer(*_inputs())
    assert score.reasoning == RATIONALE
    assert score.metadata["rationale"] == RATIONALE
    assert score.metadata["choice"] == "C"
    assert score.metadata["_threshold"] == 0.7


async def test_async_adapter_puts_the_rationale_in_reasoning() -> None:
    scorer = _create_autoevals_async_scorer(_JudgeWithRationale, "Judge", 0.7)
    score = await scorer(*_inputs())
    assert score.reasoning == RATIONALE
    assert score.metadata["choice"] == "C"


def test_reasoning_is_none_when_the_judge_gave_no_rationale() -> None:
    scorer = _create_autoevals_scorer(_JudgeWithoutRationale, "Judge", 0.7)
    score = scorer(*_inputs())
    assert score.reasoning is None
    assert score.value == 0.4
    assert score.passed is False
