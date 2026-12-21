---
sidebar_position: 1
---

# Agent Evals

## Make agent readiness measurable

Agent Evals helps teams determine whether an AI agent continues to behave as
expected as prompts, models, tools, and data change. Instead of relying on a
successful demo or a one-time review, teams define the behaviors that matter
and evaluate them consistently across every version.

Engineers get fast feedback about regressions. Mission owners get documented,
repeatable evidence to support readiness decisions. Evaluations can check
whether the agent gave the expected answer, used the right tools, or left a
system in the expected state.

## Challenge

Teams building AI agents have no standard way to verify agent behavior across
changes. Every prompt tweak, model swap, or tool update is a gamble. Teams rely
on manual spot checks instead of systematic measurement, and regressions slip
through undetected until they reach production.

## Solution

Agent Evals brings structured evaluation to any AI agent. Define expected
behavior once, as evals for targeted regression tests or as
[benchmarks](./guides/benchmarks.md) for broad capability scorecards, then run them automatically on every change.
Agent Evals works with OpenAI Agents, LangChain, Strands, or custom code.

## Benefits

- **Catch regressions early.** Wire evals into CI/CD as quality gates. When a
  failure mode appears, fix it and confirm it will not come back.
- **Iterate with confidence.** Swap models, rewrite prompts, or add tools, and
  know in minutes whether the agent still meets the standard.
- **Stay framework agnostic.** Use one evaluation library for any Python agent.
  No lock-in and no rewrites when you change frameworks.

:::note Outcome
Agent Evals brings a data-driven approach to agent improvement. Catch issues at
deployment, detect drift in production, and iterate based on evidence, not
intuition.
:::

## Evals and benchmarks

- **Evals** protect against a specific failure mode. When a team fixes a
  problem, an eval helps ensure that it does not return.
- **[Benchmarks](./guides/benchmarks.md)** measure behavior across many scenarios, grouped by capability,
  so teams can see where the agent improved and where it regressed.

Teams can run these checks during development as well as in CI/CD.

## Technical overview

[Agent Evals](https://github.com/boozallen/agent-evals) is a Python library. It can run locally or
integrate with [Braintrust](https://www.braintrust.dev/),
[MLflow](https://mlflow.org/), and [LangFuse](https://langfuse.com/). Use
`run_eval`
or `run_eval_async`
for targeted evaluations and [`run_benchmark_async`](./guides/benchmarks.md)
for capability benchmarks.

## Explore the documentation

- **[Quickstart](./getting-started/quickstart.md)** — install and run your first eval
- **[Architecture](./guides/architecture.md)** — hexagonal design, ports and adapters, rationale
- **[Benchmarks](./guides/benchmarks.md)** — YAML benchmark schema and `run_benchmark_async`
- **[Scorers](./guides/scorers.md)** — native, Autoevals, and AgentEvals scorers
- **[Platforms](./guides/platforms.md)** — Braintrust, MLflow, LangFuse, and local adapters
- **[Converters](./guides/converters.md)** — framework message normalizers
- **[Writing a new adapter](./guides/new-adapter-dev-guide.md)** — step-by-step guide
