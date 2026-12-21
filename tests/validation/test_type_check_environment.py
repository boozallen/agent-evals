# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""The type checker checks the environment ``uv run`` activates, never a fixed folder.

``[tool.ty.environment] python`` names the interpreter ty resolves imports
against. Naming ``./.venv`` there type-checks against whatever happens to be
in that folder: a Windows ``.venv`` seen from WSL, or a stale one beside
the environment uv actually synced (``UV_PROJECT_ENVIRONMENT``), and
``just type-check`` then fails, or checks the wrong packages. Without the
setting ty uses the environment ``uv run`` activates. This check fails a
change that pins it again.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_ty_environment_names_no_interpreter() -> None:
    config = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    environment = config.get("tool", {}).get("ty", {}).get("environment", {})

    assert "python" not in environment, (
        "[tool.ty.environment] must not set `python`: ty then checks the "
        "environment `uv run` activates rather than a fixed folder"
    )
