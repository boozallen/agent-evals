# Smoke Test

Fast local gate for this library. Run the steps **in order**. If this
gate fails, stop and fix it before deeper install or walkthrough checks.

This page is the authoritative smoke sequence for
`/foundry-qakit:generate-test-plan`. The README keeps the full contributor
and consumer stories; the kit does not re-order those into smoke.

## 1. Sync and run the local gate

```bash
just setup
just check
```

`just setup` installs dependencies and pre-commit hooks.
`just check` runs lint, format, type-check, and tests in one pass.

## 2. Run the test suite on its own

```bash
just test          # full pytest suite with coverage
```

## 3. Build the wheel

```bash
uv build
```

Wheels and sdists land under repo-root `dist/`.

## 4. Install the library into a throwaway consumer project

One representative consumer install is enough for smoke. Full install
variants (pinned tag, extras) live under [Install](../README.md#install)
and [Contributing](../CONTRIBUTING.md).

macOS, Linux and WSL:

```bash
mkdir -p /tmp/ae-smoke-consumer
cd /tmp/ae-smoke-consumer
uv init --python 3.14
uv add --dev "agent-evals @ git+https://github.com/boozallen/agent-evals"
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force "$env:TEMP\ae-smoke-consumer" | Out-Null
Set-Location "$env:TEMP\ae-smoke-consumer"
uv init --python 3.14
uv add --dev "agent-evals @ git+https://github.com/boozallen/agent-evals"
```

## 5. Import-check the installed package

```bash
uv run python -c "import agent_evals; print(agent_evals.__version__)"
```

## Where to go next

- **[README — Local Development & Verification](../README.md#local-development--verification)** — per-recipe lint / format / type-check / wheel verify
- **[README — Install](../README.md#install)** — consumer `uv add` forms and extras
- **[Contributing](../CONTRIBUTING.md)** — fork setup and PR process
- **[Benchmarks](./foundry/guides/benchmarks.md)** — capability scoreboard docs
