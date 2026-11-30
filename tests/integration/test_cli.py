from __future__ import annotations

import importlib
import re
import subprocess
import sys

import pytest
from conftest import patch_dummy_loaders

from corr_vars.cli import main
from corr_vars.cli.scaffold import SKILL_DIR, init_study, install_skill, package_name
from corr_vars.cli.study import (
    StudyError,
    find_study,
    parse_deletions,
    pull_argv,
    push_argv,
    require_study,
)

from typing import TYPE_CHECKING

# The package exports the `main` function under the module's name.
CLI = importlib.import_module("corr_vars.cli.main")

if TYPE_CHECKING:
    from pathlib import Path

    from corr_vars.cli.study import Study

    from collections.abc import Callable

CORR_TOML = """
[study]
name = "s"
project = "demo"

[server]
host = "data-server"
path = "{path}"
"""


def write_study(root: Path, remote: str = "~/studies/s") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "corr.toml").write_text(CORR_TOML.format(path=remote))
    return root


class TestFindStudy:
    def test_walks_up_to_corr_toml(self, tmp_path: Path) -> None:
        root = write_study(tmp_path / "s")
        (root / "extraction").mkdir()
        study = find_study(root / "extraction")
        assert study is not None
        assert study.root == root.resolve()
        assert study.project == "demo"

    def test_outside_a_study(self, tmp_path: Path) -> None:
        assert find_study(tmp_path) is None
        with pytest.raises(StudyError, match=r"corr\.toml"):
            require_study(tmp_path)


class TestTransferArgv:
    def test_push_mirrors_code_only(self, tmp_path: Path) -> None:
        study = require_study(write_study(tmp_path / "s"))
        argv = push_argv(study)
        assert argv[:3] == ["rsync", "-az", "--delete"]
        assert "--exclude=/output*/" in argv
        assert "--exclude=.env" in argv
        assert argv[-2:] == [f"{study.root}/", "data-server:~/studies/s/"]

    def test_push_without_delete(self, tmp_path: Path) -> None:
        study = require_study(write_study(tmp_path / "s"))
        assert "--delete" not in push_argv(study, delete=False)

    def test_parse_deletions(self) -> None:
        itemized = "*deleting   exploration/nb.ipynb\n<f+++++++++ config.py\n*deleting   old.py\n"
        assert parse_deletions(itemized) == ["exploration/nb.ipynb", "old.py"]

    def test_pull_fetches_output_agg_only(self, tmp_path: Path) -> None:
        study = require_study(write_study(tmp_path / "s"))
        argv = pull_argv(study, dry_run=True)
        assert "--dry-run" in argv
        assert "--delete" not in argv
        assert argv[-2:] == [
            "data-server:~/studies/s/output_agg/",
            f"{study.root / 'output_agg'}/",
        ]

    @pytest.mark.parametrize("build", [push_argv, pull_argv])
    def test_refuses_on_the_server(
        self, tmp_path: Path, build: Callable[[Study], list[str]]
    ) -> None:
        root = write_study(tmp_path / "s", remote=str(tmp_path / "s"))
        with pytest.raises(StudyError, match="on the server already"):
            build(require_study(root))

    def test_needs_a_server(self, tmp_path: Path) -> None:
        root = tmp_path / "s"
        root.mkdir()
        (root / "corr.toml").write_text('[study]\nproject = "demo"\n')
        with pytest.raises(StudyError, match="No server configured"):
            push_argv(require_study(root))


class TestPushConfirmation:
    """`corr push` deletes server-only files only when confirmed."""

    @pytest.fixture
    def runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
        monkeypatch.chdir(write_study(tmp_path / "s"))
        calls: list[list[str]] = []

        def fake_run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            calls.append(argv)
            out = "*deleting   exploration/nb.ipynb\n" if "--dry-run" in argv else ""
            return subprocess.CompletedProcess(argv, 0, stdout=out)

        monkeypatch.setattr(CLI.subprocess, "run", fake_run)
        monkeypatch.setattr(CLI.shutil, "which", lambda _: "/usr/bin/rsync")
        return calls

    @pytest.mark.parametrize(
        ("tty", "answer", "flags", "deletes"),
        [
            (True, "y", [], True),
            (True, "n", [], False),
            (False, "", [], False),
            (False, "", ["--yes"], True),
        ],
    )
    def test_confirmation(
        self,
        runs: list[list[str]],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tty: bool,
        answer: str,
        flags: list[str],
        deletes: bool,
    ) -> None:
        monkeypatch.setattr(sys.stdin, "isatty", lambda: tty)
        monkeypatch.setattr("builtins.input", lambda _: answer)
        assert main(["push", *flags]) == 0
        assert "exploration/nb.ipynb" in capsys.readouterr().out
        final = runs[-1]
        assert "--dry-run" not in final
        assert ("--delete" in final) is deletes

    def test_nothing_to_delete_does_not_ask(
        self, runs: list[list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_deletions(
            argv: list[str], **_: object
        ) -> subprocess.CompletedProcess[str]:
            runs.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="<f+++ a.py\n")

        monkeypatch.setattr(CLI.subprocess, "run", no_deletions)
        monkeypatch.setattr("builtins.input", lambda _: pytest.fail("asked"))
        assert main(["push"]) == 0
        assert "--delete" not in runs[-1]


class TestInstallSkill:
    def test_replaces_an_old_copy(self, tmp_path: Path) -> None:
        stale = tmp_path / SKILL_DIR / "references" / "removed.md"
        stale.parent.mkdir(parents=True)
        stale.write_text("old")
        target = install_skill(tmp_path)
        assert (target / "SKILL.md").read_text().startswith("---\nname: corr\n")
        assert not stale.exists()

    def test_links_in_skill_resolve(self, tmp_path: Path) -> None:
        target = install_skill(tmp_path)
        text = (target / "SKILL.md").read_text()
        for link in re.findall(r"\]\((references/[^)]+)\)", text):
            assert (target / link).is_file(), link


class TestInitStudy:
    def test_scaffold(self, tmp_path: Path) -> None:
        root = tmp_path / "My Study"
        init_study(
            root,
            project="demo",
            source="charite_demo",
            host="h",
            remote_path="~/studies/my-study",
        )
        assert not list(root.rglob("*.tmpl"))
        assert (root / ".gitignore").read_text().count("output/") == 1
        assert (root / "CLAUDE.md").read_text() == "@AGENTS.md\n"
        assert (root / SKILL_DIR / "SKILL.md").is_file()
        assert (root / "output_agg" / ".gitkeep").is_file()
        assert (root / "output").is_dir()
        assert 'name = "my-study"' in (root / "pyproject.toml").read_text()
        study = require_study(root)
        assert study.project == "demo"
        assert study.source == "charite_demo"
        assert study.server() == ("h", "~/studies/my-study")
        assert '"charite_demo": {}' in (root / "config.py").read_text()
        assert "corr-vars[charite-demo]>=2.2" in (root / "pyproject.toml").read_text()

    def test_without_host_no_server(self, tmp_path: Path) -> None:
        root = tmp_path / "s"
        init_study(
            root, project="p", source="charite_demo", host=None, remote_path="~/s"
        )
        assert "[server]" not in (root / "corr.toml").read_text()
        with pytest.raises(StudyError, match="No server configured"):
            require_study(root).server()

    def test_refuses_a_non_empty_directory(self, tmp_path: Path) -> None:
        (tmp_path / "x").write_text("")
        with pytest.raises(FileExistsError):
            init_study(
                tmp_path, project="p", source="charite_demo", host="h", remote_path="r"
            )

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="study code uses tomllib")
    def test_template_runs_on_dummy_data(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "s"
        init_study(root, project="demo", source="dummy", host="h", remote_path="~/s")
        # Run the study's own entry points in-process, with the loaders swapped
        # for the Hypothesis-drawn dummy data of conftest (no network, no DB).
        patch_dummy_loaders(monkeypatch)
        monkeypatch.setenv("CORR_CONCEPTS_API_KEY", "test_key")
        monkeypatch.chdir(root)
        monkeypatch.syspath_prepend(str(root))
        study_modules = ("config", "common", "extraction", "analysis")
        for name in list(sys.modules):
            if name.split(".")[0] in study_modules:
                monkeypatch.delitem(sys.modules, name)
        try:
            extraction = importlib.import_module("extraction.main")
            analysis = importlib.import_module("analysis.main")
            extraction.main(["--log-level", "WARNING"])
            analysis.main(["--log-level", "WARNING"])
        finally:
            for name in list(sys.modules):
                if name.split(".")[0] in study_modules:
                    del sys.modules[name]
        assert (root / "output" / "cohort.corr3").is_file()
        assert (root / "output_agg" / "codebook.md").is_file()
        assert (root / "output_agg" / "table1.csv").is_file()


class TestPackageName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("My Study 2!", "my-study-2"), ("__", "study")],
    )
    def test_sanitises(self, tmp_path: Path, name: str, expected: str) -> None:
        assert package_name(tmp_path / name) == expected


class TestMain:
    def test_init_without_network(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CORR_CONCEPTS_API_KEY", "k")
        root = tmp_path / "s"
        argv = ["init", str(root), "--project", "demo", "--host", "data-server"]
        assert main([*argv, "--no-git"]) == 0
        assert require_study(root).server() == ("data-server", "~/studies/s")

    def test_init_needs_a_host(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = ["init", str(tmp_path / "s"), "--project", "demo", "--no-git"]
        assert main(argv) == 1
        assert "--host" in capsys.readouterr().err
        assert not (tmp_path / "s").exists()

    def test_init_without_key_or_tty_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CORR_CONCEPTS_API_KEY", raising=False)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        argv = ["init", str(tmp_path / "s"), "--host", "h", "--no-git"]
        assert main(argv) == 1
        assert not (tmp_path / "s").exists()

    def test_init_demo_needs_no_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CORR_CONCEPTS_API_KEY", raising=False)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        root = tmp_path / "s"
        assert main(["init", str(root), "--demo", "--no-git"]) == 0
        study = require_study(root)
        assert (study.project, study.source) == ("demo", "charite_demo")
        assert study.api_key == "cak_demo_0d2b53ac"
        assert "server" not in study.config
        assert '"charite_demo": {}' in (root / "config.py").read_text()
        assert "corr-vars[charite-demo]>=2.2" in (root / "pyproject.toml").read_text()

    def test_init_demo_refuses_a_host(self, tmp_path: Path) -> None:
        argv = ["init", str(tmp_path / "s"), "--demo", "--host", "h", "--no-git"]
        assert main(argv) == 1
        assert not (tmp_path / "s").exists()

    def test_push_outside_a_study(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        assert main(["push"]) == 1
        assert "corr.toml" in capsys.readouterr().err

    def test_concepts_need_a_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("CORR_CONCEPTS_PROJECT", raising=False)
        assert main(["concepts", "search", "lactate"]) == 1

    def test_concepts_search_says_when_truncated(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from corr_vars.concepts.client import ConceptsApiClient

        page = {
            "rows": [
                {
                    "name": "blood_lactate",
                    "types": ["laboratory"],
                    "doc_clinical_excerpt": "Lactate in blood.",
                }
            ],
            "total": 3,
        }
        monkeypatch.setenv("CORR_CONCEPTS_API_KEY", "k")
        monkeypatch.setattr(ConceptsApiClient, "search", lambda *_a, **_k: page)
        assert (
            main(["concepts", "search", "lact", "--project", "p", "--limit", "1"]) == 0
        )
        out = capsys.readouterr().out
        assert "blood_lactate  types=laboratory" in out
        assert "Lactate in blood." in out
        assert "(1 of 3;" in out

    def test_codebook(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from corr_vars import Cohort

        patch_dummy_loaders(monkeypatch)
        cohort = Cohort(
            obs_level="icu_stay",
            sources={"dummy": {}},
            load_default_vars=False,
            logger_args={"level": "WARNING"},
            project="test_project",
            api_key="test_key",
        )
        cohort.save(tmp_path / "cohort.corr3")
        out = tmp_path / "agg"
        assert main(["codebook", str(tmp_path / "cohort.corr3"), "-o", str(out)]) == 0
        assert (out / "codebook.json").is_file()
