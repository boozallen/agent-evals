# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Async detection goes through ``inspect``, never ``asyncio.iscoroutinefunction``.

``asyncio.iscoroutinefunction`` is deprecated since Python 3.14 and slated for removal in
3.16; every call warned on every test run and will break the adapters on that release.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEPRECATED = "asyncio.iscoroutinefunction("


def test_no_source_or_test_calls_the_deprecated_asyncio_check() -> None:
    offenders = [
        str(path.relative_to(REPO))
        for folder in ("src", "tests")
        for path in (REPO / folder).rglob("*.py")
        if path != Path(__file__) and DEPRECATED in path.read_text(encoding="utf-8")
    ]
    assert offenders == []
