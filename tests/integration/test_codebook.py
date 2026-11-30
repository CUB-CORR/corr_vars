from __future__ import annotations

import json
from datetime import datetime, timedelta

import polars as pl
import pytest

from corr_vars.core.codebook import (
    SUPPRESSED,
    build_codebook,
    codebook_markdown,
    summarise_column,
    write_codebook,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from corr_vars import Cohort


class TestSummariseColumn:
    def test_numeric_has_quantiles_but_no_extremes(self) -> None:
        entry = summarise_column(pl.Series("age", list(range(200))))
        assert entry["kind"] == "numeric"
        assert set(entry["quantiles"]) == {"p1", "p25", "p50", "p75", "p99"}
        assert "min" not in entry
        assert "max" not in entry

    def test_small_numeric_drops_tails(self) -> None:
        entry = summarise_column(pl.Series("age", list(range(20))))
        assert set(entry["quantiles"]) == {"p25", "p50", "p75"}

    def test_numeric_below_min_count_has_no_quantiles(self) -> None:
        entry = summarise_column(pl.Series("age", [1.0, 2.0, None]))
        assert entry["quantiles"] is None
        assert entry["pct_missing"] == pytest.approx(33.3)

    def test_rare_levels_are_suppressed(self) -> None:
        values = ["a"] * 10 + ["b"] * 9 + [None]
        entry = summarise_column(pl.Series("sex", values))
        assert entry["kind"] == "categorical"
        assert entry["levels"] == {"a": 10, "b": SUPPRESSED}

    def test_min_count_is_configurable(self) -> None:
        entry = summarise_column(pl.Series("sex", ["a"] * 3), min_count=3)
        assert entry["levels"] == {"a": 3}

    def test_boolean_counts_levels(self) -> None:
        entry = summarise_column(pl.Series("flag", [True] * 12 + [False] * 2))
        assert entry["levels"] == {"true": 12, "false": SUPPRESSED}

    def test_datetimes_are_coarsened_to_month(self) -> None:
        times = [datetime(2024, 1, d, 13, 37) for d in range(1, 12)]
        times.append(datetime(2024, 3, 5))
        entry = summarise_column(pl.Series("icu_admission", times))
        assert entry["months"] == {"2024-01": 11, "2024-03": SUPPRESSED}

    @pytest.mark.parametrize("name", ["icu_stay_id", "patient_id", "some_id"])
    def test_id_columns_show_missingness_only(self, name: str) -> None:
        entry = summarise_column(pl.Series(name, list(range(50))))
        assert entry["kind"] == "id"
        assert not {"quantiles", "levels"} & entry.keys()

    def test_free_text_has_no_levels(self) -> None:
        entry = summarise_column(pl.Series("note", [f"text {i}" for i in range(60)]))
        assert entry["kind"] == "free_text"
        assert "levels" not in entry

    def test_struct_is_summarised_per_field(self) -> None:
        series = pl.Series(
            "sofa_detail", [{"cns": i % 3, "renal": "x"} for i in range(12)]
        )
        entry = summarise_column(series)
        assert entry["fields"]["cns"]["kind"] == "numeric"
        assert entry["fields"]["renal"]["levels"] == {"x": 12}

    def test_duration_in_hours(self) -> None:
        series = pl.Series("los", [timedelta(hours=h) for h in range(10)])
        entry = summarise_column(series)
        assert entry["quantiles_hours"]["p50"] == pytest.approx(4.5)


@pytest.fixture
def cohort_frames() -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    t0 = datetime(2024, 1, 1)
    obs = pl.DataFrame(
        {
            "icu_stay_id": list(range(12)),
            "icu_admission": [t0] * 12,
            "age": [40 + i for i in range(12)],
        }
    )
    lactate = pl.DataFrame(
        {
            "icu_stay_id": [0, 0, 1] * 4,
            "recordtime": [t0 + timedelta(hours=h) for h in range(12)],
            "value": [1.5] * 12,
            "value_unit": ["mmol/L"] * 12,
        }
    )
    return obs, {"blood_lactate": lactate}


class TestBuildCodebook:
    def test_obsm_frame(
        self, cohort_frames: tuple[pl.DataFrame, dict[str, pl.DataFrame]]
    ) -> None:
        obs, obsm = cohort_frames
        codebook = build_codebook(
            obs,
            obsm,
            primary_key="icu_stay_id",
            anchor="icu_admission",
            concept_versions={"blood_lactate": [{"source": "charite_demo", "version": 3}]},
        )
        entry = codebook["obsm"]["blood_lactate"]
        assert entry["rows_per_observation"]["n_with_rows"] == 2
        assert entry["hours_from_anchor"]["p50"] == pytest.approx(5.5)
        assert entry["value_unit"]["levels"] == {"mmol/L": 12}
        assert entry["concept"] == [{"source": "charite_demo", "version": 3}]

    def test_no_patient_values_leak(
        self, cohort_frames: tuple[pl.DataFrame, dict[str, pl.DataFrame]]
    ) -> None:
        obs, obsm = cohort_frames
        codebook = build_codebook(
            obs, obsm, primary_key="icu_stay_id", anchor="icu_admission"
        )
        text = json.dumps(codebook, default=str)
        # The youngest and oldest age (40, 51) are single patients' values.
        assert '"40' not in text
        assert "51" not in text

    def test_write_renders_both_files(
        self,
        cohort_frames: tuple[pl.DataFrame, dict[str, pl.DataFrame]],
        tmp_path: Path,
    ) -> None:
        obs, obsm = cohort_frames
        codebook = build_codebook(
            obs, obsm, primary_key="icu_stay_id", anchor="icu_admission"
        )
        md_path, json_path = write_codebook(codebook, tmp_path / "output_agg")
        assert json.loads(json_path.read_text())["n_observations"] == 12
        assert "### `blood_lactate`" in md_path.read_text()
        assert md_path.read_text() == codebook_markdown(codebook)


class TestCohortCodebook:
    def test_dummy_cohort(self, dummy_cohort: Cohort, tmp_path: Path) -> None:
        # The dummy_cohort fixture (tests/integration/conftest.py) draws obs and
        # variable data from Hypothesis strategies, with no data source behind it.
        dummy_cohort.add_variable("heart_rate_dynamic")
        codebook = dummy_cohort.codebook(tmp_path)
        assert codebook["obs"][dummy_cohort.primary_key]["kind"] == "id"
        assert "heart_rate_dynamic" in codebook["obsm"]
        assert (tmp_path / "codebook.md").is_file()
        assert (tmp_path / "codebook.json").is_file()
