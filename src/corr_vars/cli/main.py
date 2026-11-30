"""The ``corr`` command: study scaffolding, concept lookup, codebook and transfers.

Every command works on its own: ``corr concepts``, ``corr codebook``,
``corr login`` and ``corr skill install`` need no ``corr.toml``.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from corr_vars import Cohort, __version__
from corr_vars.cli.scaffold import (
    DEMO_PROJECT,
    SKILL_DIR,
    init_study,
    install_skill,
    package_name,
)
from corr_vars.cli.study import (
    AGG_DIR,
    CONFIG_FILE,
    StudyError,
    find_study,
    parse_deletions,
    pull_argv,
    push_argv,
    require_study,
)
from corr_vars.concepts.client import ConceptsApiClient
from corr_vars.concepts.credentials import (
    env_file_path,
    resolve_api_key,
    write_api_key,
)
from corr_vars.concepts.routing import ApiRoute, load_routing
from corr_vars.concepts.spec import parse_version_selector
from corr_vars.core.codebook import DEFAULT_MIN_COUNT
from corr_vars.definitions.exceptions import ConceptsApiError

from typing import Any, Final

DEFAULT_SOURCE: Final[str] = "charite_demo"
"""Source whose Concepts API endpoint is used outside a study, and the source of
a new study, when ``--source`` is not given."""

MAX_LISTED_DELETIONS: Final[int] = 30
"""How many to-be-deleted server files ``corr push`` lists before summarising."""

PROJECT_ENV_VAR: Final[str] = "CORR_CONCEPTS_PROJECT"
"""Fallback for ``--project`` outside a study."""

SEARCH_FIELDS: Final[tuple[str, ...]] = ("types", "sources", "doc_status")
"""Row fields ``corr concepts search`` prints after the name, when present."""


def _out(text: str = "") -> None:
    sys.stdout.write(f"{text}\n")


def _interactive() -> bool:
    return sys.stdin.isatty()


def _endpoint(args: argparse.Namespace) -> str:
    if args.url:
        return args.url
    route = load_routing().resolve(_source(args))
    if not isinstance(route, ApiRoute):
        raise StudyError(f"Source {_source(args)!r} is not served by a Concepts API.")
    return route.url


def _source(args: argparse.Namespace) -> str:
    study = find_study()
    return args.source or (study.source if study else None) or DEFAULT_SOURCE


def _project(args: argparse.Namespace) -> str:
    study = find_study()
    project = (
        args.project
        or (study.project if study else None)
        or os.environ.get(PROJECT_ENV_VAR)
    )
    if not project:
        raise StudyError(
            f"No project: pass --project, run inside a study ({CONFIG_FILE}) or "
            f"set {PROJECT_ENV_VAR}."
        )
    return project


def _client(args: argparse.Namespace) -> ConceptsApiClient:
    study = find_study()
    return ConceptsApiClient(
        _endpoint(args),
        project=_project(args),
        api_key=study.api_key if study else None,
    )


# -- login -------------------------------------------------------------------


def check_key(url: str, api_key: str) -> list[str]:
    """Validate an API key with a live ``GET /projects``.

    Args:
        url (str): Concepts API base URL.
        api_key (str): The key.

    Returns:
        list[str]: The projects the key can read (empty if the endpoint does
        not list them).

    Raises:
        StudyError: If the key is rejected or the endpoint is unreachable.
    """
    # The listing is not project-scoped; the client only insists on a name.
    client = ConceptsApiClient(url, project="-", api_key=api_key)
    try:
        rows = client.list_projects() or []
    except ConceptsApiError as exc:
        raise StudyError(str(exc)) from exc
    finally:
        client.close()
    return sorted({str(row.get("name")) for row in rows if row.get("name")})


def _login(url: str) -> list[str]:
    api_key = getpass.getpass("Concepts API key: ").strip()
    if not api_key:
        raise StudyError("No key entered.")
    projects = check_key(url, api_key)
    path = write_api_key(api_key)
    _out(f"Key stored in {path} (mode 600).")
    return projects


def cmd_login(args: argparse.Namespace) -> None:
    """Prompt for an API key, validate it and store it in ``~/.config/corr/.env``."""
    projects = _login(_endpoint(args))
    if projects:
        _out(f"Projects: {', '.join(projects)}")


# -- init / skill --------------------------------------------------------------


def _choose_project(projects: list[str]) -> str:
    if len(projects) == 1:
        return projects[0]
    if not projects or not _interactive():
        raise StudyError("Pass --project.")
    for number, name in enumerate(projects, 1):
        _out(f"  {number}. {name}")
    choice = input("Project number: ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(projects):
        raise StudyError(f"Not a project number: {choice!r}")
    return projects[int(choice) - 1]


def _init_project(args: argparse.Namespace) -> str:
    url = _endpoint(args)
    api_key = resolve_api_key()
    if api_key is None:
        if not _interactive():
            raise StudyError("No Concepts API key. Run `corr login` first.")
        projects = _login(url)
    else:
        projects = [] if args.project else check_key(url, api_key)
    return args.project or _choose_project(projects)


def cmd_init(args: argparse.Namespace) -> None:
    """Scaffold a new study directory."""
    directory = Path(args.directory)
    if directory.exists() and any(directory.iterdir()):
        raise StudyError(f"{directory} exists and is not empty.")
    if args.demo and args.host:
        raise StudyError("A --demo study runs locally only: drop --host.")
    if not args.host and not args.demo:
        raise StudyError("Pass --host: the server that holds the data (push/pull).")
    project = DEMO_PROJECT if args.demo else _init_project(args)
    remote_path = args.remote_path or f"~/studies/{package_name(directory)}"
    init_study(
        directory,
        project=project,
        source=args.source or DEFAULT_SOURCE,
        host=args.host,
        remote_path=remote_path,
        demo=args.demo,
    )
    if not args.no_git and shutil.which("git"):
        subprocess.run(["git", "init", "-q", str(directory)], check=True)
    where = "local only" if args.demo else f"server {args.host}:{remote_path}"
    _out(f"Created {directory} (project {project!r}, {where}).")
    _out(
        "Next: cd into it, `uv sync`, `uv run pre-commit install`, then ask your agent."
    )


def cmd_skill_install(args: argparse.Namespace) -> None:
    """Copy the packaged skill into a project."""
    target = install_skill(Path(args.directory))
    _out(f"Installed the corr skill in {target}")


# -- concepts --------------------------------------------------------------------


def cmd_concepts_search(args: argparse.Namespace) -> None:
    """Search concepts like the concept browser (names, description, docs)."""
    page = _client(args).search(
        args.term,
        taxonomy=args.taxonomy,
        status=args.status,
        source=args.filter_source,
        types=args.type,
        page_size=args.limit,
    )
    if args.json:
        _out(json.dumps(page, indent=2, default=str))
        return
    rows = page["rows"]
    for row in rows:
        extra = [f"{key}={_join(row[key])}" for key in SEARCH_FIELDS if row.get(key)]
        _out("  ".join([str(row.get("name", "?")), *extra]))
        if row.get("doc_clinical_excerpt"):
            _out(f"    {row['doc_clinical_excerpt']}")
    total = page.get("total", len(rows))
    if not rows:
        _out(f"No concept matches {args.term!r}.")
    elif total > len(rows):
        _out(f"({len(rows)} of {total}; --limit up to 200, or narrow the term)")


def _join(value: Any) -> str:
    return ",".join(map(str, value)) if isinstance(value, list) else str(value)


def _concept_dict(concept: Any) -> dict[str, Any]:
    return {
        "name": concept.name,
        "taxonomy": concept.taxonomy,
        "id": concept.id,
        "version": concept.version,
        "doc_status": concept.doc_status,
        "deprecated": concept.deprecated,
        "doc_clinical": concept.doc_clinical,
        "doc_implementation": concept.doc_implementation,
        "doc_caveats": concept.doc_caveats,
        "sources": {
            name: {"json": source.json, "py": source.py, "py_locked": source.py_locked}
            for name, source in concept.sources.items()
        },
    }


def cmd_concepts_show(args: argparse.Namespace) -> None:
    """Print a concept's documentation and per-source definition."""
    taxonomy = args.taxonomy or load_routing().taxonomy
    concepts = _client(args).get_concepts(
        taxonomy, args.name, parse_version_selector("latest")
    )
    _out(json.dumps([_concept_dict(c) for c in concepts], indent=2, default=str))


# -- codebook / push / pull ----------------------------------------------------------


def cmd_codebook(args: argparse.Namespace) -> None:
    """Write ``codebook.{md,json}`` for a saved cohort."""
    study = find_study()
    output = args.output or (study.root / AGG_DIR if study else Path(AGG_DIR))
    Cohort.load(args.file).codebook(output, min_count=args.min_count)
    _out(f"Wrote {Path(output) / 'codebook.md'} and codebook.json")


def _rsync(argv: list[str]) -> None:
    if shutil.which(argv[0]) is None:
        raise StudyError("rsync not found. On Windows, run corr inside WSL.")
    _out(" ".join(argv))
    subprocess.run(argv, check=True)


def _confirm_deletions(deletions: list[str], *, assume_yes: bool) -> bool:
    shown = deletions[:MAX_LISTED_DELETIONS]
    _out(f"This push would delete {len(deletions)} file(s) on the server:")
    for path in shown:
        _out(f"  {path}")
    if len(deletions) > len(shown):
        _out(f"  … and {len(deletions) - len(shown)} more")
    if assume_yes:
        return True
    if not _interactive():
        _out("Not deleting them (no terminal to confirm; pass --yes to delete).")
        return False
    answer = input("Enter y to delete them, n to push without deleting: ")
    return answer.strip().lower() in ("y", "yes")


def cmd_push(args: argparse.Namespace) -> None:
    """Copy the study's code to the server, deleting stale files only on confirmation."""
    study = require_study()
    if args.dry_run:
        _rsync(push_argv(study, dry_run=True))
        return
    plan = push_argv(study, dry_run=True)
    if shutil.which(plan[0]) is None:
        raise StudyError("rsync not found. On Windows, run corr inside WSL.")
    itemized = subprocess.run(plan, check=True, capture_output=True, text=True).stdout
    deletions = parse_deletions(itemized)
    delete = bool(deletions) and _confirm_deletions(deletions, assume_yes=args.yes)
    _rsync(push_argv(study, delete=delete))


def cmd_pull(args: argparse.Namespace) -> None:
    """Fetch ``output_agg/`` from the server."""
    _rsync(pull_argv(require_study(), dry_run=args.dry_run))


# -- parser ------------------------------------------------------------------------


def _api_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", help="Concepts API project (default: corr.toml)")
    parser.add_argument("--url", help="Concepts API base URL (default: routing)")
    parser.add_argument(
        "--source", help=f"source whose endpoint to use (default: {DEFAULT_SOURCE})"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the ``corr`` argument parser.

    Returns:
        argparse.ArgumentParser: The parser; each subcommand sets ``func``.
    """
    parser = argparse.ArgumentParser(prog="corr", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True, metavar="command")

    p = sub.add_parser("init", help="scaffold a new study")
    p.add_argument("directory")
    p.add_argument(
        "--host",
        help="server for push/pull: anything ssh accepts (required without --demo)",
    )
    p.add_argument("--remote-path", help="study root on the server")
    p.add_argument("--no-git", action="store_true", help="skip git init")
    p.add_argument(
        "--demo",
        action="store_true",
        help="public charite_demo data and demo Concepts API, no key needed",
    )
    _api_options(p)
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("login", help=f"store an API key in {env_file_path()}")
    _api_options(p)
    p.set_defaults(func=cmd_login)

    skill = sub.add_parser("skill", help="the coding-agent skill")
    skill_sub = skill.add_subparsers(required=True, metavar="action")
    p = skill_sub.add_parser("install", help=f"copy the skill into DIR/{SKILL_DIR}")
    p.add_argument("directory", nargs="?", default=".")
    p.set_defaults(func=cmd_skill_install)

    concepts = sub.add_parser("concepts", help="look up concepts")
    concepts_sub = concepts.add_subparsers(required=True, metavar="action")
    p = concepts_sub.add_parser(
        "search", help="search names, description and docs, like the browser"
    )
    p.add_argument("term")
    p.add_argument("--status", action="append", default=[], help="doc_status")
    p.add_argument(
        "--only-source",
        dest="filter_source",
        action="append",
        default=[],
        help="configured for this source",
    )
    p.add_argument("--type", action="append", default=[], help="config type")
    p.add_argument("--taxonomy", help="default: the API's")
    p.add_argument("--limit", type=int, default=50, help="rows (max 200)")
    p.add_argument("--json", action="store_true", help="print the raw page")
    _api_options(p)
    p.set_defaults(func=cmd_concepts_search)
    p = concepts_sub.add_parser("show", help="documentation and definition")
    p.add_argument("name")
    p.add_argument("--taxonomy", help="default: corr_v1")
    _api_options(p)
    p.set_defaults(func=cmd_concepts_show)

    p = sub.add_parser("codebook", help="privacy-safe codebook of a .corr3 file")
    p.add_argument("file")
    p.add_argument("-o", "--output", help=f"directory (default: {AGG_DIR})")
    p.add_argument(
        "--min-count", type=int, default=DEFAULT_MIN_COUNT, help="suppress counts below"
    )
    p.set_defaults(func=cmd_codebook)

    for name, func, text in (
        ("push", cmd_push, "rsync the study code to the server"),
        ("pull", cmd_pull, f"rsync {AGG_DIR}/ from the server"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--dry-run", action="store_true")
        if name == "push":
            p.add_argument(
                "-y",
                "--yes",
                action="store_true",
                help="delete server files missing locally without asking",
            )
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``corr`` command.

    Args:
        argv (list[str] | None): Arguments, default ``sys.argv[1:]``.

    Returns:
        int: The exit status.
    """
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (StudyError, ConceptsApiError, FileExistsError) as exc:
        sys.stderr.write(f"corr: {exc}\n")
        return 1
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    return 0
