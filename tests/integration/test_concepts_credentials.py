from __future__ import annotations

import stat

import pytest

from corr_vars.concepts.credentials import (
    API_KEY_ENV_VAR,
    LEGACY_API_KEY_ENV_VAR,
    env_file_path,
    read_env_file,
    resolve_api_key,
    write_api_key,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class TestReadEnvFile:
    def test_parses_comments_export_and_quotes(self, tmp_path: Path) -> None:
        path = tmp_path / ".env"
        path.write_text("# c\n\nexport A='1'\nB = \"two\"\nnoequals\n")
        assert read_env_file(path) == {"A": "1", "B": "two"}

    def test_missing_file(self, tmp_path: Path) -> None:
        assert read_env_file(tmp_path / "nope") == {}


class TestResolveApiKey:
    @pytest.fixture(autouse=True)
    def _no_env_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(API_KEY_ENV_VAR, raising=False)

    def test_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert resolve_api_key() is None
        monkeypatch.setenv(LEGACY_API_KEY_ENV_VAR, "legacy")
        with pytest.warns(FutureWarning, match=LEGACY_API_KEY_ENV_VAR):
            assert resolve_api_key() == "legacy"
        write_api_key(" from-file ")
        assert resolve_api_key() == "from-file"
        monkeypatch.setenv(API_KEY_ENV_VAR, "from-env")
        assert resolve_api_key() == "from-env"
        assert resolve_api_key("explicit") == "explicit"


class TestWriteApiKey:
    def test_mode_600_and_keeps_other_values(self) -> None:
        path = env_file_path()
        path.parent.mkdir(parents=True)
        path.write_text(f"OTHER=x\n{API_KEY_ENV_VAR}=old\n")
        write_api_key("new")
        assert read_env_file(path) == {"OTHER": "x", API_KEY_ENV_VAR: "new"}
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
