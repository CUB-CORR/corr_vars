"""Copy the packaged agent skill and the study template into a directory."""

from __future__ import annotations

import re
import shutil
import string
from importlib.resources import files

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from importlib.abc import Traversable
    from pathlib import Path

SKILL_NAME: Final[str] = "corr"
"""Name of the packaged skill, and its directory under ``.claude/skills``."""

SKILL_DIR: Final[str] = f".claude/skills/{SKILL_NAME}"
"""Where the skill is installed, relative to a project (OpenCode reads it too)."""

TEMPLATE_SUFFIX: Final[str] = ".tmpl"
"""Every template file carries it, so the repo's linters skip the study code."""

DOT_PREFIX: Final[str] = "dot-"
"""Template files named ``dot-x`` become ``.x``: a packaged ``.gitignore`` would
apply to the template itself."""

EMPTY_DIRS: Final[tuple[str, ...]] = (
    "protocol",
    "exploration",
    "output_agg",
)
"""Directories created empty, with a ``.gitkeep`` so git tracks them."""

UNTRACKED_DIRS: Final[tuple[str, ...]] = ("output",)
"""Created empty but ignored by git: patient-level output stays on the server."""

DEMO_SOURCE: Final[str] = "charite_demo"
"""Public synthetic source of ``corr init --demo``; needs no server access."""

DEMO_PROJECT: Final[str] = "demo"
"""Project on the demo Concepts API."""

DEMO_API_KEY: Final[str] = "cak_demo_0d2b53ac"
"""Public read-only key of the demo Concepts API; safe to commit."""


def server_block(host: str | None, remote_path: str) -> str:
    """Render the ``[server]`` table of ``corr.toml``.

    Args:
        host (str | None): Server for ``corr push`` / ``corr pull``; ``None``
            writes no table (a local-only study).
        remote_path (str): Study root on the server.

    Returns:
        str: The TOML text, empty without a host.
    """
    if host is None:
        return ""
    return (
        "[server]\n"
        f'host = "{host}"  # anything ssh accepts: ~/.ssh/config alias, user@host\n'
        f'path = "{remote_path}"  # study root on the server (corr push / corr pull)\n'
    )


def _agent_files() -> Traversable:
    return files("corr_vars.agent")


def _copy_tree(source: Traversable, target: Path) -> list[Path]:
    written = []
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name == "__pycache__":
            continue
        if item.is_dir():
            written += _copy_tree(item, target / item.name)
        else:
            path = target / item.name
            path.write_bytes(item.read_bytes())
            written.append(path)
    return written


def install_skill(project_dir: Path) -> Path:
    """Copy the packaged skill into ``<project_dir>/.claude/skills/corr``.

    An existing copy is replaced, so re-running after a corr-vars upgrade
    brings the skill up to date. Nothing else in the project is touched.

    Args:
        project_dir (Path): Any project directory.

    Returns:
        Path: The installed skill directory.
    """
    target = project_dir / SKILL_DIR
    if target.exists():
        shutil.rmtree(target)
    _copy_tree(_agent_files() / "skill" / SKILL_NAME, target)
    return target


def package_name(directory: Path) -> str:
    """Turn a directory name into a valid project / package name.

    Args:
        directory (Path): The study directory.

    Returns:
        str: Lower case, runs of other characters replaced by ``-``.
    """
    name = re.sub(r"[^a-z0-9]+", "-", directory.resolve().name.lower()).strip("-")
    return name or "study"


def _render(source: Traversable, target: Path, values: dict[str, str]) -> None:
    for item in source.iterdir():
        name = item.name.removesuffix(TEMPLATE_SUFFIX)
        if name.startswith(DOT_PREFIX):
            name = "." + name.removeprefix(DOT_PREFIX)
        if item.is_dir():
            if item.name != "__pycache__":
                (target / name).mkdir(exist_ok=True)
                _render(item, target / name, values)
            continue
        text = item.read_text(encoding="utf-8")
        # safe_substitute: a `$` in study code that is not a placeholder stays.
        rendered = string.Template(text).safe_substitute(values)
        (target / name).write_text(rendered, encoding="utf-8")


def init_study(
    directory: Path,
    *,
    project: str,
    source: str,
    host: str | None,
    remote_path: str,
    demo: bool = False,
) -> list[str]:
    """Scaffold a study in `directory` from the packaged template.

    Args:
        directory (Path): New or empty directory.
        project (str): Concepts API project for ``corr.toml``.
        source (str): Data source of the study (``config.SOURCES``).
        host (str | None): Server for ``corr push`` / ``corr pull``; ``None``
            writes no ``[server]`` table.
        remote_path (str): Study root on the server.
        demo (bool): Use the public charite_demo source and the demo API key
            (`project` should then be :data:`DEMO_PROJECT`).

    Returns:
        list[str]: The top-level entries created.

    Raises:
        FileExistsError: If `directory` exists and is not empty.
    """
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{directory} exists and is not empty.")
    directory.mkdir(parents=True, exist_ok=True)

    if demo:
        source = DEMO_SOURCE
    values = {
        "study_name": package_name(directory),
        "project": project,
        "source": source,
        "sources": f'{{"{source}": {{}}}}',
        # charite_demo's comorbidity scores need the optional extra.
        "extras": "[charite-demo]" if source == "charite_demo" else "",
        "api_key_line": (
            f'api_key = "{DEMO_API_KEY}"          # public demo key' if demo else ""
        ),
        # A demo study runs locally only: no server for push / pull.
        "server_block": "" if demo else server_block(host, remote_path),
    }
    _render(_agent_files() / "template", directory, values)
    for name in EMPTY_DIRS:
        (directory / name).mkdir(exist_ok=True)
        (directory / name / ".gitkeep").touch()
    for name in UNTRACKED_DIRS:
        (directory / name).mkdir(exist_ok=True)
    install_skill(directory)
    return sorted(path.name for path in directory.iterdir())
