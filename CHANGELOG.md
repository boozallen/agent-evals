# Changelog

All notable changes to this project are documented in this file.

## [2.0.1] - 2026-12-21

### Breaking Changes

- Encryption at rest is now opt-in: set `FOUNDRY_EVALS_ENABLE_ENCRYPTION=true` alongside `FOUNDRY_EVALS_ENCRYPTION_KEY` to keep encrypted output; the key alone now raises `ValueError`

### Fixes

- The autoevals LLM-judge adapters put the judge's rationale in `Score.reasoning`
- Raise the minimum `mlflow` to `>=3.17.2` (was `>=3.6.0`)
- Raise locked transitive dependencies to patched releases: `cryptography` 50.0.2, `urllib3` 2.8.0, `gitpython` 3.2.1, and `virtualenv` 21.15.5 (dev only)
- Raise the locked `filelock` to 4.3.3 (was 3.32.3), past the CVEs `pip-audit` reports against releases before 4.3.0
- The MLflow, LangFuse and Braintrust adapters detect async tasks and scorers with `inspect.iscoroutinefunction`, not the deprecated `asyncio.iscoroutinefunction`
- LangFuse `pull_traces` reads from LangFuse v4 servers
- `ty` checks the environment `uv run` activates

### Maintenance

- The README, quickstart and scorers guide examples run on one local Ollama model, `llama3.1:8b`, in place of `gpt-oss:20b`
- Raise the minimum `foundry-agent-core` to `>=1.4.0` (was `>=1.2.0`), its newest release
- The `langchain` install extra is removed; `langchain-core` is a required dependency

## [1.0.0] - 2026-09-11

- Initial public release
