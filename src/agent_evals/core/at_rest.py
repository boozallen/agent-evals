# Copyright 2026 Booz Allen Hamilton Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in encryption for records written to local disk.

Encryption is off unless ``FOUNDRY_EVALS_ENABLE_ENCRYPTION`` is ``true``. When
it is on, the key is read from ``FOUNDRY_EVALS_ENCRYPTION_KEY`` and callers wrap
each record in an AES-256-GCM envelope. When it is off, no key is read and
callers write each record unencrypted.
"""

import functools
import logging
import os

from foundry_agent_core.encryption import load_encryption_key

logger = logging.getLogger(__name__)

ENABLE_ENCRYPTION_ENV_VAR = "FOUNDRY_EVALS_ENABLE_ENCRYPTION"
ENCRYPTION_KEY_ENV_VAR = "FOUNDRY_EVALS_ENCRYPTION_KEY"

_TRUE = "true"
_FALSE = "false"


def encryption_enabled() -> bool:
    """Return whether encryption at rest is turned on.

    An unset or empty variable means off. Any value other than ``true`` or
    ``false`` (case-insensitive) is rejected, so a typo cannot silently turn
    encryption off.

    Raises:
        ValueError: The variable holds a value other than ``true`` or ``false``.
    """
    raw = os.getenv(ENABLE_ENCRYPTION_ENV_VAR, "").strip().lower()
    if raw in ("", _FALSE):
        return False
    if raw == _TRUE:
        return True
    raise ValueError(f"{ENABLE_ENCRYPTION_ENV_VAR} must be 'true' or 'false'")


@functools.cache
def _log_unencrypted_once() -> None:
    logger.info(
        "Records are written unencrypted; set %s=true to encrypt them",
        ENABLE_ENCRYPTION_ENV_VAR,
    )


def load_at_rest_key() -> bytes | None:
    """Return the encryption key, or ``None`` when encryption is off.

    A key with encryption off is rejected, so a deployment that sets only the
    key cannot write unencrypted records by mistake. With encryption off and no
    key, one INFO record per process says records are written unencrypted.

    Raises:
        ValueError: The enable flag holds an unrecognised value, or encryption
            is off and the key is set.
        AgentCreationError: Encryption is on and the key is missing or invalid.
    """
    if not encryption_enabled():
        if os.getenv(ENCRYPTION_KEY_ENV_VAR):
            raise ValueError(
                f"{ENCRYPTION_KEY_ENV_VAR} is set but {ENABLE_ENCRYPTION_ENV_VAR} "
                f"is not 'true'. Set {ENABLE_ENCRYPTION_ENV_VAR}=true to encrypt, "
                f"or unset {ENCRYPTION_KEY_ENV_VAR} to write unencrypted records."
            )
        _log_unencrypted_once()
        return None
    return load_encryption_key(ENCRYPTION_KEY_ENV_VAR)
