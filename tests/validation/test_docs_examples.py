# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""The guides' examples run against the code they describe.

Each test reads a documented example out of its Markdown page and exercises it
the way a reader would, so a guide cannot drift from the library without a test
naming the page and the block.
"""

import importlib
import inspect
import re
from pathlib import Path

import pytest
import yaml

from agent_evals import BenchmarkResult, EvalExample, EvalResult, Score, TaskResult
from agent_evals.adapters.platforms.local import LocalConfig
from agent_evals.benchmark.config import BenchmarkConfig
from agent_evals.benchmark.loader import load_benchmark
from agent_evals.core._registries import (
    config_reader_registry,
    platform_registry,
    precondition_registry,
    success_checker_registry,
)
from agent_evals.core.ports.platform import Platform
from agent_evals.core.ports.scorer import Scorer

for family in (
    "platforms",
    "preconditions",
    "success_checkers",
    "benchmark_config_readers",
):
    importlib.import_module(f"agent_evals.adapters.{family}")

REPO = Path(__file__).resolve().parents[2]
GUIDES = REPO / "docs" / "foundry" / "guides"
FENCE = re.compile(r"```(?P<lang>[a-z]+)\n(?P<body>.*?)\n```", re.DOTALL)


def fenced_blocks(page: Path, lang: str) -> list[str]:
    return [
        m.group("body")
        for m in FENCE.finditer(page.read_text(encoding="utf-8"))
        if m.group("lang") == lang
    ]


def benchmark_yaml_blocks() -> list[tuple[str, str]]:
    found = []
    for page in [*sorted(GUIDES.glob("*.md")), REPO / "README.md"]:
        for body in fenced_blocks(page, "yaml"):
            runnable = "file://" not in body and not re.search(r"<[a-z]+>", body)
            if re.match(r"(benchmark|capabilities):", body) and runnable:
                found.append((page.name, body))
    return found


YAML_BLOCKS = benchmark_yaml_blocks()


@pytest.mark.parametrize(
    ("page", "body"),
    YAML_BLOCKS,
    ids=[f"{page}-{n}" for n, (page, _) in enumerate(YAML_BLOCKS)],
)
def test_every_documented_benchmark_yaml_validates(
    page: str, body: str, tmp_path: Path
) -> None:
    data = yaml.safe_load(body)
    if "benchmark" not in data:
        data = {"benchmark": "doc-example", "platform": {"name": "local"}, **data}
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    config = load_benchmark(
        path,
        platform_registry=platform_registry,
        precondition_registry=precondition_registry,
        success_checker_registry=success_checker_registry,
        config_reader_registry=config_reader_registry,
    )
    assert isinstance(config, BenchmarkConfig)
    assert config.capabilities, f"{page}: the example declares no capabilities"


async def test_the_adapter_guides_length_scorers_accept_a_long_output() -> None:
    namespace: dict = {}
    for body in fenced_blocks(GUIDES / "new-adapter-dev-guide.md", "python"):
        if "/ 100.0" in body:
            exec(body, namespace)  # noqa: S102 - the guide's own example, run as a reader would
    long_output = TaskResult(output="x" * 150)
    assert namespace["my_simple_scorer"](long_output).value == 1.0
    score = await namespace["LengthScorer"](threshold=0.5)(long_output)
    assert score.value == 1.0 and score.passed


def _eval_result(
    examples: list[EvalExample], pass_rates: dict[str, float]
) -> EvalResult:
    return EvalResult(
        experiment_id="doc",
        experiment_url="doc",
        platform="local",
        scores=pass_rates,
        pass_rates=pass_rates,
        examples=examples,
        summary={"total_examples": len(examples)},
    )


def test_the_benchmarks_guide_micro_average_skips_capabilities_without_the_scorer() -> (
    None
):
    block = next(
        body
        for body in fenced_blocks(GUIDES / "benchmarks.md", "python")
        if "micro_avg" in body
    )
    passed = Score(name="StateMatch", value=1.0, passed=True)
    failed = Score(name="StateMatch", value=0.0, passed=False)
    tool = Score(name="ToolCallExactMatch", value=1.0, passed=True)
    lights = _eval_result(
        [
            EvalExample(input="a", output="ok", scores={"StateMatch": passed}),
            EvalExample(input="b", output="ok", scores={"StateMatch": failed}),
        ],
        {"StateMatch": 0.5},
    )
    doors = _eval_result(
        [EvalExample(input="c", output="ok", scores={"ToolCallExactMatch": tool})],
        {"ToolCallExactMatch": 1.0},
    )
    namespace = {
        "result": BenchmarkResult(
            benchmark="doc", eval_results={"lights": lights, "doors": doors}
        )
    }
    exec(block, namespace)  # noqa: S102 - the guide's own example
    assert namespace["micro_avg"] == 0.5


def test_the_adapter_guides_platform_listing_names_every_real_parameter() -> None:
    listing = next(
        body
        for body in fenced_blocks(GUIDES / "new-adapter-dev-guide.md", "python")
        if body.startswith("class Platform(Protocol):")
    )
    for method in ("evaluate", "aevaluate", "pull_traces"):
        for parameter in inspect.signature(getattr(Platform, method)).parameters:
            if parameter != "self":
                assert re.search(rf"\b{parameter}\b", listing), (
                    f"{method}'s {parameter!r} is missing from the guide's listing"
                )
    assert "config_class" in listing
    assert "PlatformConfig | None" in listing and "EvalConfig | None" in listing


def test_the_scorers_guide_states_the_real_scorer_contract() -> None:
    text = (GUIDES / "scorers.md").read_text(encoding="utf-8")
    assert "context" not in inspect.signature(Scorer.__call__).parameters
    assert "**context required" not in text
    assert "is required by the [Scorer]" not in text


def test_the_platforms_guide_names_the_real_results_directory() -> None:
    text = (GUIDES / "platforms.md").read_text(encoding="utf-8")
    assert "./local_eval_results" in (
        LocalConfig.model_fields["output_dir"].description or ""
    )
    assert "./local_eval_results/experiments/" in text
    assert "~/.agent-evals" not in text
