# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Parallel execution proof tests.

Scorers of one example are in flight together: each one is held until all of
them have entered, so a sequential runner times out inside the first scorer and
a parallel one releases them all at once. No clock is read.
"""

import pytest
from helpers.scorers import ConcurrencyProbe, make_probed_scorer

from agent_evals import TaskResult, run_eval_async
from agent_evals.core.types import ExampleData


async def _echo(x: str) -> TaskResult:
    return TaskResult(output=f"output_{x}")


@pytest.mark.asyncio
async def test_three_scorers_are_in_flight_together():
    probe = ConcurrencyProbe(expected=3)
    scorers = [make_probed_scorer(probe, name=f"Slow{i}") for i in range(1, 4)]

    result = await run_eval_async(
        task=_echo, dataset=[ExampleData(input="test")], scorers=scorers
    )

    assert set(result.examples[0].scores) == {"Slow1", "Slow2", "Slow3"}
    assert probe.peak == 3


@pytest.mark.asyncio
async def test_five_async_scorers_are_in_flight_together_and_each_scores():
    probe = ConcurrencyProbe(expected=5)
    scorers = [make_probed_scorer(probe, name=f"S{i}") for i in range(1, 6)]

    result = await run_eval_async(
        task=_echo, dataset=[ExampleData(input="test")], scorers=scorers
    )

    assert len(result.examples[0].scores) == 5
    for i in range(1, 6):
        assert result.examples[0].scores[f"S{i}"].value == 1.0
    assert probe.peak == 5
