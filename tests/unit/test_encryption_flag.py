# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the FOUNDRY_EVALS_ENABLE_ENCRYPTION flag."""

import io
import json
import logging
from pathlib import Path

import pytest
from foundry_agent_core.encryption import is_encrypted
from foundry_agent_core.exceptions import AgentCreationError

from agent_evals import ExpectedResult, Score, TaskResult, run_eval
from agent_evals.adapters.platforms.local import LocalConfig, LocalPlatform
from agent_evals.benchmark.artifacts import _write_report
from agent_evals.benchmark.types import BenchmarkResult
from agent_evals.core.at_rest import (
    _log_unencrypted_once,
    encryption_enabled,
    load_at_rest_key,
)
from agent_evals.core.types import EvalExample, EvalResult, ExampleData

SENSITIVE_INPUT = "TOP_SECRET_CREDENTIAL_XYZ_12345"
UNICODE_TEXT = "日本語のテスト 🚀"


def _windows_default_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make an unspecified text encoding resolve to cp1252, as on Windows."""
    real = io.text_encoding
    monkeypatch.setattr(
        io,
        "text_encoding",
        lambda encoding, *_: real(encoding) if encoding else "cp1252",
    )


def _run_local_eval(
    output_dir: Path, input_value: str = SENSITIVE_INPUT, output: str = "ok"
) -> Path:
    def task(input_value):
        return TaskResult(output=output)

    def scorer(output: TaskResult, expected: ExpectedResult, **kwargs) -> Score:
        return Score(name="pass", value=1.0, passed=True, reasoning=None, metadata={})

    run_eval(
        task=task,
        dataset=[
            ExampleData(input=input_value, expected=ExpectedResult(expected="ok"))
        ],
        scorers=[scorer],
        platform=LocalConfig(experiment="flag_test", output_dir=str(output_dir)),
    )
    return next(output_dir.rglob("results.jsonl")).parent


def _benchmark_result(agent_name: str = "test-agent") -> BenchmarkResult:
    return BenchmarkResult(
        benchmark="synthetic",
        agent_name=agent_name,
        agent_version="1.0",
        eval_results={
            "lights": EvalResult(
                experiment_id="x",
                experiment_url="file:///tmp/x",
                platform="local",
                scores={},
                pass_rates={},
                examples=[],
                summary={"total_examples": 0, "successful_examples": 0},
            )
        },
    )


class TestFlagParsing:
    def test_unset_means_off(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", raising=False)
        assert encryption_enabled() is False

    @pytest.mark.parametrize("value", ["", "false", "FALSE", " False "])
    def test_false_values_mean_off(self, monkeypatch: pytest.MonkeyPatch, value: str):
        monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", value)
        assert encryption_enabled() is False

    @pytest.mark.parametrize("value", ["true", "TRUE", " True "])
    def test_true_values_mean_on(self, monkeypatch: pytest.MonkeyPatch, value: str):
        monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", value)
        assert encryption_enabled() is True

    @pytest.mark.parametrize("value", ["1", "yes", "on", "ture"])
    def test_other_values_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ):
        monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", value)
        with pytest.raises(ValueError, match="FOUNDRY_EVALS_ENABLE_ENCRYPTION"):
            encryption_enabled()

    def test_report_writer_rejects_an_invalid_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", "ture")
        with pytest.raises(ValueError, match="FOUNDRY_EVALS_ENABLE_ENCRYPTION"):
            _write_report(_benchmark_result(), results_dir=tmp_path)

    def test_rejected_value_is_not_echoed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", "Tru3-Secret-Looking")
        with pytest.raises(ValueError) as excinfo:
            encryption_enabled()
        assert "secret" not in str(excinfo.value).lower()


class TestEncryptionOff:
    @pytest.fixture(autouse=True)
    def _disable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", raising=False)
        monkeypatch.delenv("FOUNDRY_EVALS_ENCRYPTION_KEY", raising=False)

    def test_no_key_required(self):
        assert load_at_rest_key() is None
        LocalPlatform()

    def test_unencrypted_is_logged_once(self, caplog):
        _log_unencrypted_once.cache_clear()
        with caplog.at_level(logging.INFO, logger="agent_evals.core.at_rest"):
            load_at_rest_key()
            load_at_rest_key()
        messages = [r.message for r in caplog.records]
        assert len(messages) == 1
        assert "FOUNDRY_EVALS_ENABLE_ENCRYPTION=true" in messages[0]

    @pytest.mark.parametrize("flag", [None, "", "false"])
    def test_key_without_flag_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, flag: str | None
    ):
        if flag is not None:
            monkeypatch.setenv("FOUNDRY_EVALS_ENABLE_ENCRYPTION", flag)
        monkeypatch.setenv("FOUNDRY_EVALS_ENCRYPTION_KEY", "ab" * 32)
        with pytest.raises(ValueError, match="FOUNDRY_EVALS_ENCRYPTION_KEY is set"):
            LocalPlatform()
        with pytest.raises(ValueError, match="FOUNDRY_EVALS_ENCRYPTION_KEY is set"):
            _write_report(_benchmark_result(), results_dir=Path("unused"))

    def test_local_artifacts_match_unencrypted_format(self, tmp_path: Path):
        exp_dir = _run_local_eval(tmp_path)

        metadata_text = (exp_dir / "metadata.json").read_text(encoding="utf-8")
        summary_text = (exp_dir / "summary.json").read_text(encoding="utf-8")
        lines = (exp_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        metadata = json.loads(metadata_text)
        summary = json.loads(summary_text)
        records = [json.loads(line) for line in lines]

        assert metadata_text == json.dumps(metadata, indent=2)
        assert summary_text == json.dumps(summary, indent=2)
        assert metadata["platform"] == "local"
        assert summary["total_examples"] == 1
        assert records[0]["input"] == SENSITIVE_INPUT
        assert not any(is_encrypted(r) for r in [metadata, summary, *records])

    def test_results_lines_are_written_as_serialized(self, tmp_path: Path):
        exp_dir = _run_local_eval(tmp_path)

        line = (exp_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]

        assert line == EvalExample.model_validate_json(line).model_dump_json()

    def test_benchmark_report_is_markdown(self, tmp_path: Path):
        result = _benchmark_result()

        path = _write_report(result, results_dir=tmp_path)

        assert path.read_text(encoding="utf-8") == result.to_markdown()

    def test_unicode_results_are_written_as_utf8(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _windows_default_encoding(monkeypatch)

        exp_dir = _run_local_eval(tmp_path, UNICODE_TEXT, output=UNICODE_TEXT)

        record = json.loads(
            (exp_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert record["input"] == UNICODE_TEXT
        assert record["output"] == UNICODE_TEXT
        json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
        json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))

    def test_unicode_report_is_written_as_utf8(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _windows_default_encoding(monkeypatch)
        result = _benchmark_result(agent_name=UNICODE_TEXT)

        path = _write_report(result, results_dir=tmp_path)

        assert path.read_text(encoding="utf-8") == result.to_markdown()


class TestEncryptionOn:
    def test_missing_key_is_rejected(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("FOUNDRY_EVALS_ENCRYPTION_KEY", raising=False)
        with pytest.raises(AgentCreationError, match="FOUNDRY_EVALS_ENCRYPTION_KEY"):
            LocalPlatform()

    def test_malformed_key_is_rejected(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("FOUNDRY_EVALS_ENCRYPTION_KEY", "abc")
        with pytest.raises(AgentCreationError, match="64-character hex"):
            LocalPlatform()

    def test_each_record_has_its_own_nonce(self, tmp_path: Path):
        exp_dir = _run_local_eval(tmp_path)

        envelopes = [
            json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8")),
            json.loads((exp_dir / "summary.json").read_text(encoding="utf-8")),
            *(
                json.loads(line)
                for line in (exp_dir / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ),
        ]
        nonces = [envelope["nonce"] for envelope in envelopes]
        assert len(nonces) == len(set(nonces))

    def test_local_artifacts_are_encrypted(self, tmp_path: Path):
        exp_dir = _run_local_eval(tmp_path)

        assert SENSITIVE_INPUT not in (exp_dir / "results.jsonl").read_text(
            encoding="utf-8"
        )
        assert is_encrypted(
            json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
        )
        assert is_encrypted(
            json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
        )

    def test_benchmark_report_is_encrypted(self, tmp_path: Path):
        path = _write_report(_benchmark_result(), results_dir=tmp_path)

        assert is_encrypted(json.loads(path.read_text(encoding="utf-8")))
