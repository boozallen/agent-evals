# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Concurrency tests for async execution.

Each test counts how many scorers are in flight at the same moment and holds them
there until the expected number has arrived, so a runner that overlaps its work
passes at once and one that serializes it times out. No test reads a clock.
"""

import pytest
from helpers.scorers import ConcurrencyProbe, make_probed_scorer

from agent_evals import ExpectedResult, TaskResult, run_eval_async
from agent_evals.core.types import EvalConfig, ExampleData


def _dataset(n: int) -> list[ExampleData]:
    return [
        ExampleData(input=str(i), expected=ExpectedResult(expected=str(i)))
        for i in range(n)
    ]


async def _echo(x: str) -> TaskResult:
    return TaskResult(output=x)


@pytest.mark.asyncio
async def test_an_examples_scorers_run_at_the_same_time():
    probe = ConcurrencyProbe(expected=5)
    scorers = [make_probed_scorer(probe, name=f"Scorer{i}") for i in range(1, 6)]

    result = await run_eval_async(task=_echo, dataset=_dataset(1), scorers=scorers)

    assert len(result.examples[0].scores) == 5
    assert probe.peak == 5


@pytest.mark.asyncio
async def test_every_example_and_every_scorer_run_together_up_to_the_limit():
    num_examples, num_scorers = 10, 5
    probe = ConcurrencyProbe(expected=num_examples * num_scorers)
    scorers = [make_probed_scorer(probe, name=f"Scorer{i}") for i in range(num_scorers)]

    result = await run_eval_async(
        task=_echo,
        dataset=_dataset(num_examples),
        scorers=scorers,
        config=EvalConfig(max_concurrent_tests=num_examples),
    )

    assert len(result.examples) == num_examples
    assert all(len(example.scores) == num_scorers for example in result.examples)
    assert probe.peak == num_examples * num_scorers


@pytest.mark.asyncio
async def test_a_limit_of_one_still_overlaps_an_examples_scorers_but_not_its_examples():
    num_examples, num_scorers = 4, 5
    probe = ConcurrencyProbe(expected=num_scorers)
    scorers = [make_probed_scorer(probe, name=f"Scorer{i}") for i in range(num_scorers)]

    result = await run_eval_async(
        task=_echo,
        dataset=_dataset(num_examples),
        scorers=scorers,
        config=EvalConfig(max_concurrent_tests=1),
    )

    assert len(result.examples) == num_examples
    assert probe.peak == num_scorers
