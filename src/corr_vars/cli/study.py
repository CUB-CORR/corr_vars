"""A study's ``corr.toml`` and the rsync commands of ``corr push`` / ``corr pull``.

``corr.toml`` sits at the study root and holds no per-user data:

.. code-block:: toml

    [study]
    name = "my-study"
    project = "my-project"                # Concepts API project
    source = "charite_demo"               # data source; picks the Concepts API

    [server]
    host = "data-server"                  # anything ssh accepts
    path = "~/studies/my-study"           # remote study root
"""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from dataclasses import dataclass
from typing import Any, Final

CONFIG_FILE: Final[str] = "corr.toml"
"""Name of the study configuration file at the study root."""

AGG_DIR: Final[str] = "output_agg"
"""Aggregated, transferable results: the only directory ``corr pull`` fetches."""

PUSH_EXCLUDES: Final[tuple[str, ...]] = (
    "/output*/",
    ".env",
    "*.corr3",
    ".git/",
    ".venv/",
    "__pycache__/",
    ".ruff_cache/",
    ".pytest_cache/",
)
"""Never pushed. rsync does not delete excluded paths on the server either, so
``--delete`` leaves the server's ``output*/`` and ``.venv/`` alone."""


class StudyError(Exception):
    """A user-facing error of the study commands; the CLI prints its message."""


@dataclass(frozen=True)
class Study:
    """A study root and its parsed ``corr.toml``.

    Args:
        root (Path): Directory holding ``corr.toml``.
        config (dict[str, Any]): The parsed file.
    """

    root: Path
    config: dict[str, Any]

    @property
    def project(self) -> str | None:
        """The Concepts API project of ``[study].project``."""
        return self.config.get("study", {}).get("project")

    @property
    def source(self) -> str | None:
        """The data source of ``[study].source``; it picks the Concepts API."""
        return self.config.get("study", {}).get("source")

    @property
    def api_key(self) -> str | None:
        """The ``[study].api_key`` (only demo studies set it)."""
        return self.config.get("study", {}).get("api_key")

    def server(self) -> tuple[str, str]:
        """Return ``(host, path)`` of ``[server]``.

        Raises:
            StudyError: If there is no complete ``[server]`` table.
        """
        server = self.config.get("server") or {}
        if not server.get("host") or not server.get("path"):
            raise StudyError(
                f"No server configured: add a [server] table (host, path) to "
                f"{CONFIG_FILE}."
            )
        return str(server["host"]), str(server["path"]).rstrip("/")


def find_study(start: Path | None = None) -> Study | None:
    """Find the closest ``corr.toml`` at or above `start`.

    Args:
        start (Path | None): Where to start, default the working directory.

    Returns:
        Study | None: The study, or ``None`` outside a study.
    """
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        path = directory / CONFIG_FILE
        if path.is_file():
            with path.open("rb") as handle:
                return Study(root=directory, config=tomllib.load(handle))
    return None


def require_study(start: Path | None = None) -> Study:
    """Like :func:`find_study`, but a missing ``corr.toml`` is an error.

    Raises:
        StudyError: Outside a study.
    """
    study = find_study(start)
    if study is None:
        raise StudyError(f"No {CONFIG_FILE} here or in a parent directory.")
    return study


def _guard_not_on_server(study: Study, path: str) -> None:
    if Path(path).expanduser().resolve() == study.root:
        raise StudyError(
            "You are on the server already — nothing to push/pull. "
            "Run your script here."
        )


def push_argv(study: Study, *, dry_run: bool = False, delete: bool = True) -> list[str]:
    """Build the rsync command copying the study's code to the server.

    Args:
        study (Study): The study.
        dry_run (bool): Only list what would change.
        delete (bool): Also delete server files that no longer exist locally
            (outside the excluded paths).

    Returns:
        list[str]: The command.

    Raises:
        StudyError: Without a server, or when run on the server itself.
    """
    host, path = study.server()
    _guard_not_on_server(study, path)
    argv = ["rsync", "-az", *(["--delete"] if delete else [])]
    argv += [f"--exclude={pattern}" for pattern in PUSH_EXCLUDES]
    if dry_run:
        argv += ["--dry-run", "--itemize-changes"]
    return [*argv, f"{study.root}/", f"{host}:{path}/"]


def parse_deletions(itemized: str) -> list[str]:
    """Pick the deleted paths out of ``rsync --itemize-changes`` output.

    Args:
        itemized (str): The output of a ``--dry-run --itemize-changes`` run.

    Returns:
        list[str]: Paths rsync would delete, relative to the remote root.
    """
    prefix = "*deleting"
    return [
        line.removeprefix(prefix).strip()
        for line in itemized.splitlines()
        if line.startswith(prefix)
    ]


def pull_argv(study: Study, *, dry_run: bool = False) -> list[str]:
    """Build the rsync command fetching ``output_agg/`` from the server.

    Args:
        study (Study): The study.
        dry_run (bool): Only list what would change.

    Returns:
        list[str]: The command.

    Raises:
        StudyError: Without a server, or when run on the server itself.
    """
    host, path = study.server()
    _guard_not_on_server(study, path)
    argv = ["rsync", "-az"]
    if dry_run:
        argv += ["--dry-run", "--itemize-changes"]
    return [*argv, f"{host}:{path}/{AGG_DIR}/", f"{study.root / AGG_DIR}/"]
