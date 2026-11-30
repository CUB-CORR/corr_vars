from __future__ import annotations

import json
from datetime import datetime, timedelta

import polars as pl
import pytest

from corr_vars.core.codebook import (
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
        entry = summarise_column(pl.Series("age", list(range(1000))))
        assert entry["kind"] == "numeric"
        assert set(entry["quantiles"]) == {"p1", "p25", "p50", "p75", "p99"}
        assert "min" not in entry
        assert "max" not in entry

    def test_small_numeric_drops_tails(self) -> None:
        entry = summarise_column(pl.Series("age", list(range(40))))
        assert set(entry["quantiles"]) == {"p25", "p50", "p75"}

    @pytest.mark.parametrize(("n", "expected"), [(19, set()), (20, {"p50"})])
    def test_percentile_needs_min_count_on_each_side(
        self, n: int, expected: set[str]
    ) -> None:
        entry = summarise_column(pl.Series("age", [float(i) for i in range(n)]))
        assert set(entry["quantiles"] or ()) == expected

    def test_tails_need_min_count_beyond_them(self) -> None:
        # Regression: n = 336 used to report p1 ~ the 4th smallest value.
        entry = summarise_column(pl.Series("age", list(range(336))))
        assert set(entry["quantiles"]) == {"p25", "p50", "p75"}
        assert entry["quantiles"]["p25"] >= 10

    def test_quantiles_are_observed_values(self) -> None:
        values = pl.Series("lab", [float(i % 30) + 0.5 for i in range(1000)])
        entry = summarise_column(values)
        assert all(q % 1 == 0.5 for q in entry["quantiles"].values())

    def test_numeric_below_min_count_has_no_quantiles(self) -> None:
        entry = summarise_column(
            pl.Series("age", [float(i) for i in range(15)] + [None])
        )
        assert entry["quantiles"] is None
        assert entry["pct_missing"] == pytest.approx(6.2)

    def test_rare_levels_are_suppressed(self) -> None:
        values = ["a"] * 10 + ["b"] * 9 + [None]
        entry = summarise_column(pl.Series("sex", values))
        assert entry["kind"] == "categorical"
        # b alone is rare, and a must go too: total - a would reveal b.
        assert entry["levels"] == {}
        assert entry["n_levels_suppressed"] == 2

    def test_rare_level_names_are_not_published(self) -> None:
        values = ["a"] * 20 + ["b"] * 15 + ["Mr Rare"] * 3 + ["Ms Rarer"] * 8
        entry = summarise_column(pl.Series("origin", values))
        assert entry["levels"] == {"a": 20, "b": 15}
        assert entry["n_levels_suppressed"] == 2
        assert "Rare" not in json.dumps(entry)

    def test_suppression_is_complementary(self) -> None:
        values = ["a"] * 30 + ["b"] * 12 + ["c"] * 3
        entry = summarise_column(pl.Series("origin", values))
        assert entry["levels"] == {"a": 30}
        assert entry["n_levels_suppressed"] == 2

    def test_min_count_is_configurable(self) -> None:
        entry = summarise_column(pl.Series("sex", ["a"] * 3), min_count=3)
        assert entry["levels"] == {"a": 3}
        assert entry["n_levels_suppressed"] == 0

    def test_boolean_counts_levels(self) -> None:
        entry = summarise_column(pl.Series("flag", [True] * 30 + [False] * 12))
        assert entry["levels"] == {"true": 30, "false": 12}

    def test_rare_boolean_level_is_not_derivable(self) -> None:
        entry = summarise_column(pl.Series("dx_lymphoma", [True] * 3 + [False] * 330))
        assert entry["levels"] == {}
        assert entry["n_levels_suppressed"] == 2

    @pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64, pl.Int32])
    def test_low_cardinality_numeric_is_counted_like_a_boolean(
        self, dtype: pl.DataType
    ) -> None:
        # Regression: a 0/1 column with 3 ones reported p99 = 0.01, revealing
        # the count that the matching boolean suppressed.
        values = pl.Series("Lymphoma", [1] * 3 + [0] * 330 + [None] * 3, dtype=dtype)
        entry = summarise_column(values)
        assert entry["kind"] == "numeric"
        assert "quantiles" not in entry
        assert entry["levels"] == {}
        assert entry["n_levels_suppressed"] == 2

    def test_low_cardinality_numeric_publishes_common_values(self) -> None:
        values = pl.Series("year", [2020] * 40 + [2021] * 50 + [2022] * 2 + [2023] * 9)
        entry = summarise_column(values)
        assert entry["levels"] == {"2021": 50, "2020": 40}
        assert entry["n_levels_suppressed"] == 2

    def test_datetimes_have_no_month_keys(self) -> None:
        # Regression: every month was a key, rare ones marked "suppressed".
        times = [datetime(2020 + i % 3, 1 + i % 12, 1 + i % 28) for i in range(300)]
        times += [datetime(1999, 5, 5)]
        entry = summarise_column(pl.Series("icu_admission", times))
        assert "months" not in entry
        assert entry["quantiles_month"] == {
            "p25": "2020-07",
            "p50": "2021-05",
            "p75": "2022-03",
        }
        # 1999 is rare; one of the 100s goes too, or n - sum would reveal it.
        assert len(entry["years"]) == 2
        assert entry["n_years_suppressed"] == 2
        assert "1999" not in json.dumps(entry)

    def test_small_datetime_column_has_no_months(self) -> None:
        times = [datetime(2024, 1, d) for d in range(1, 12)]
        entry = summarise_column(pl.Series("t0", times))
        assert entry["quantiles_month"] is None
        assert entry["years"] == {"2024": 11}

    @pytest.mark.parametrize(
        "name", ["birthdate", "date_of_birth", "birth_date", "dob", "Geburtsdatum"]
    )
    def test_dates_of_birth_have_no_distribution(self, name: str) -> None:
        times = [datetime(1950 + i % 40, 1 + i % 12, 1) for i in range(500)]
        entry = summarise_column(pl.Series(name, times))
        assert entry["kind"] == "date_of_birth"
        assert not {"quantiles_month", "years", "levels"} & entry.keys()

    def test_markdown_datetime_describes_the_whole_range(self) -> None:
        # Regression: min/max over the non-suppressed months gave 2020-10 … 2020-10.
        times = [datetime(2019 + i % 7, 1 + i % 12, 1) for i in range(400)]
        obs = pl.DataFrame({"icu_stay_id": range(400), "t0": times})
        md = codebook_markdown(
            build_codebook(obs, {}, primary_key="icu_stay_id", anchor="t0")
        )
        row = next(line for line in md.splitlines() if line.startswith("| `t0`"))
        assert "months: p25 2020-" in row
        assert "p75 2024-" in row
        assert "2019: 58" in row
        assert "2025: 57" in row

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
        assert entry["fields"]["cns"]["levels"] == {}
        assert entry["fields"]["renal"]["levels"] == {"x": 12}

    def test_duration_in_hours(self) -> None:
        series = pl.Series("los", [timedelta(hours=h) for h in range(41)])
        entry = summarise_column(series)
        assert entry["quantiles_hours"] == {"p25": 10.0, "p50": 20.0, "p75": 30.0}


@pytest.fixture
def cohort_frames() -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    t0 = datetime(2024, 1, 1)
    obs = pl.DataFrame(
        {
            "icu_stay_id": list(range(40)),
            "icu_admission": [t0] * 40,
            "age": [40 + i for i in range(40)],
        }
    )
    lactate = pl.DataFrame(
        {
            "icu_stay_id": [i % 20 for i in range(60)],
            "recordtime": [t0 + timedelta(hours=h) for h in range(60)],
            "value": [1.5 + h / 10 for h in range(60)],
            "value_unit": ["mmol/L"] * 60,
        }
    )
    # Rows of stays excluded after extraction (not in obs) must not count.
    excluded = pl.DataFrame(
        {
            "icu_stay_id": [100 + i for i in range(200)],
            "recordtime": [t0 + timedelta(hours=1000)] * 200,
            "value": [99.0] * 200,
            "value_unit": ["mg/dL"] * 200,
        }
    )
    lactate = pl.concat([lactate, excluded])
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
            concept_versions={
                "blood_lactate": [{"source": "charite_demo", "version": 3}]
            },
        )
        entry = codebook["obsm"]["blood_lactate"]
        assert entry["rows_per_observation"]["n_with_rows"] == 20
        assert entry["hours_from_anchor"]["p50"] == pytest.approx(30.0)
        assert entry["value_unit"]["levels"] == {"mmol/L": 60}
        assert entry["concept"] == [{"source": "charite_demo", "version": 3}]

    def test_obsm_is_restricted_to_obs(
        self, cohort_frames: tuple[pl.DataFrame, dict[str, pl.DataFrame]]
    ) -> None:
        # Regression: n_with_rows 1334 for 335 observations (398 %).
        obs, obsm = cohort_frames
        codebook = build_codebook(
            obs, obsm, primary_key="icu_stay_id", anchor="icu_admission"
        )
        entry = codebook["obsm"]["blood_lactate"]
        assert entry["n_rows"] == 60
        assert entry["rows_per_observation"]["n_with_rows"] == 20
        assert entry["rows_per_observation"]["pct_with_rows"] == 50.0
        assert entry["rows_per_observation"]["quantiles"] == {"p50": 3.0}
        assert entry["hours_from_anchor"]["p75"] < 60
        assert entry["value"]["quantiles"]["p75"] < 99
        assert "mg/dL" not in json.dumps(entry)

    def test_no_patient_values_leak(
        self, cohort_frames: tuple[pl.DataFrame, dict[str, pl.DataFrame]]
    ) -> None:
        obs, obsm = cohort_frames
        codebook = build_codebook(
            obs, obsm, primary_key="icu_stay_id", anchor="icu_admission"
        )
        text = json.dumps(codebook, default=str)
        # The youngest and oldest age (40, 79) are single patients' values.
        assert " 40.0" not in text
        assert "79" not in text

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
        assert json.loads(json_path.read_text())["n_observations"] == 40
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
