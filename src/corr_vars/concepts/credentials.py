"""The user-level Concepts API key file, ``~/.config/corr/.env``.

One file per user, not per study: the same key serves every study on a
machine, and the file never sits in a study directory that gets pushed or
committed. Resolution order for a key:

1. an explicit ``api_key=`` argument,
2. the ``CORR_CONCEPTS_API_KEY`` environment variable,
3. ``CORR_CONCEPTS_API_KEY`` in ``$XDG_CONFIG_HOME/corr/.env``
   (default ``~/.config/corr/.env``),
4. the legacy ``CORR_API`` environment variable, with a deprecation warning.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

from typing import Final

API_KEY_ENV_VAR: Final[str] = "CORR_CONCEPTS_API_KEY"
"""Environment variable (and key in the env file) holding the API key."""

LEGACY_API_KEY_ENV_VAR: Final[str] = "CORR_API"
"""Older studies stored the key under this name; still read, with a warning."""


def env_file_path() -> Path:
    """Return the path of the user-level env file.

    Returns:
        Path: ``$XDG_CONFIG_HOME/corr/.env``, default ``~/.config/corr/.env``.
    """
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "corr" / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``KEY=value`` file.

    Blank lines and ``#`` comments are skipped, an ``export`` prefix and
    surrounding quotes are stripped.

    Args:
        path (Path): File to read.

    Returns:
        dict[str, str]: The assignments, empty when the file does not exist.
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def resolve_api_key(api_key: str | None = None) -> str | None:
    """Find the Concepts API key, see the module docstring for the order.

    Args:
        api_key (str | None): An explicit key, which always wins.

    Returns:
        str | None: The stripped key, or ``None`` when none is configured.
    """
    candidates = (
        api_key,
        os.environ.get(API_KEY_ENV_VAR),
        read_env_file(env_file_path()).get(API_KEY_ENV_VAR),
    )
    for candidate in candidates:
        if candidate and candidate.strip():
            return candidate.strip()

    legacy = os.environ.get(LEGACY_API_KEY_ENV_VAR, "").strip()
    if legacy:
        warnings.warn(
            f"Reading the Concepts API key from {LEGACY_API_KEY_ENV_VAR}, which is "
            f"deprecated. Run `corr login` or set {API_KEY_ENV_VAR}.",
            FutureWarning,
            stacklevel=2,
        )
        return legacy
    return None


def write_api_key(api_key: str, path: Path | None = None) -> Path:
    """Store the key in the user-level env file, readable by the user only.

    Other assignments in the file are kept; the key is replaced.

    Args:
        api_key (str): The key to store.
        path (Path | None): Target file, default :func:`env_file_path`.

    Returns:
        Path: The file written.
    """
    path = path or env_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    values = read_env_file(path)
    values[API_KEY_ENV_VAR] = api_key.strip()
    # Create with 0600 before writing, so the key is never world-readable.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in values.items())
    path.chmod(0o600)
    return path
