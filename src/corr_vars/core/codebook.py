"""Privacy-safe codebook of a cohort: types, missingness and coarse distributions.

The codebook describes the *shape* of ``obs`` and ``obsm`` without any
patient-level value, so it can leave the server and be read by an analyst or a
coding agent that has no access to the data:

- every column: dtype, n, % missing, n unique;
- numeric and duration columns: p1 / p25 / p50 / p75 / p99, no min or max,
  and no percentiles at all when fewer than ``min_count`` values exist;
- categorical and boolean columns: counts per level, levels seen fewer than
  ``min_count`` times are suppressed;
- datetimes: counts per month, suppressed the same way;
- ID-like and free-text columns: dtype and missingness only;
- struct columns (``*_detail``): one entry per field.

Suppression is per cell. A suppressed count can still be bounded from the
total and the published counts; the codebook is a safeguard against
accidental disclosure, not a formal anonymisation.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from corr_vars.definitions.typing import ObsLevel
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from os import PathLike

    from collections.abc import Mapping

DEFAULT_MIN_COUNT: Final[int] = 10
"""Smallest count published; smaller level, month and sample counts are suppressed."""

MAX_LEVELS: Final[int] = 50
"""A string column with more distinct values than this is treated as free text."""

QUANTILES: Final[tuple[float, ...]] = (0.01, 0.25, 0.5, 0.75, 0.99)
"""Percentiles reported for numeric columns (no min/max: those are single values)."""

TAIL_FACTOR: Final[int] = 10
"""p1 and p99 need ``TAIL_FACTOR * min_count`` values; below that they sit next to
the minimum and maximum, and only p25 / p50 / p75 are reported."""

SUPPRESSED: Final[str] = "suppressed"
"""Marker the JSON uses for a count below ``min_count``."""


def _is_id_like(name: str) -> bool:
    return name in ObsLevel.primary_keys() or name.endswith("_id")


def _quantiles(values: pl.Series, min_count: int) -> dict[str, float] | None:
    values = values.drop_nulls()
    if values.dtype == pl.Boolean or values.len() < min_count:
        return None
    if values.dtype.is_float():
        values = values.filter(values.is_finite())
    with_tails = values.len() >= TAIL_FACTOR * min_count
    return {
        f"p{round(q * 100)}": float(values.quantile(q, interpolation="linear"))  # ty: ignore[invalid-argument-type]
        for q in QUANTILES
        if with_tails or 0.25 <= q <= 0.75
    }


def _counts(values: pl.Series, min_count: int) -> dict[str, int | str]:
    """Count each non-null level, replacing counts below `min_count`."""
    counts = (
        values.drop_nulls().cast(pl.String).value_counts(sort=True, name="n").rows()
    )
    return {str(level): (n if n >= min_count else SUPPRESSED) for level, n in counts}


def _kind(series: pl.Series, n_unique: int) -> str:
    dtype = series.dtype
    if _is_id_like(series.name):
        return "id"
    if dtype == pl.Boolean:
        return "boolean"
    if dtype.is_numeric():
        return "numeric"
    if dtype == pl.Duration:
        return "duration"
    if dtype.is_temporal():
        return "datetime"
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return "categorical" if n_unique <= MAX_LEVELS else "free_text"
    if isinstance(dtype, pl.Struct):
        return "struct"
    return "other"


def summarise_column(
    series: pl.Series, *, min_count: int = DEFAULT_MIN_COUNT
) -> dict[str, Any]:
    """Describe one column without any patient-level value.

    Args:
        series (pl.Series): The column.
        min_count (int): Smallest count published.

    Returns:
        dict[str, Any]: ``dtype``, ``kind``, ``n``, ``pct_missing``,
        ``n_unique`` and, by kind, ``quantiles`` / ``levels`` / ``months`` /
        ``fields``.
    """
    n = series.len()
    n_missing = series.null_count()
    n_unique = series.drop_nulls().n_unique() if n > n_missing else 0
    kind = _kind(series, n_unique)
    entry: dict[str, Any] = {
        "dtype": str(series.dtype),
        "kind": kind,
        "n": n,
        "pct_missing": round(100 * n_missing / n, 1) if n else None,
        "n_unique": n_unique,
    }
    if kind == "numeric":
        entry["quantiles"] = _quantiles(series, min_count)
    elif kind == "duration":
        hours = series.dt.total_seconds() / 3600
        entry["quantiles_hours"] = _quantiles(hours, min_count)
    elif kind in ("categorical", "boolean"):
        entry["levels"] = _counts(series, min_count)
    elif kind == "datetime":
        entry["months"] = _counts(series.dt.strftime("%Y-%m"), min_count)
    elif kind == "struct":
        entry["fields"] = {
            field: summarise_column(series.struct.field(field), min_count=min_count)
            for field in series.struct.fields
        }
    return entry


def _rows_per_observation(
    frame: pl.DataFrame, obs_keys: pl.Series, primary_key: str, min_count: int
) -> dict[str, Any]:
    per_key = frame.group_by(primary_key).len()
    return {
        "n_with_rows": per_key.height,
        "pct_with_rows": round(100 * per_key.height / obs_keys.len(), 1)
        if obs_keys.len()
        else None,
        "quantiles": _quantiles(per_key["len"], min_count),
    }


def _hours_from_anchor(
    frame: pl.DataFrame,
    obs: pl.DataFrame,
    primary_key: str,
    anchor: str,
    min_count: int,
) -> dict[str, float] | None:
    if "recordtime" not in frame.columns or anchor not in obs.columns:
        return None
    joined = frame.select(primary_key, "recordtime").join(
        obs.select(primary_key, anchor), on=primary_key, how="inner"
    )
    hours = (joined["recordtime"] - joined[anchor]).dt.total_seconds() / 3600
    return _quantiles(hours, min_count)


def summarise_frame(
    frame: pl.DataFrame,
    obs: pl.DataFrame,
    *,
    primary_key: str,
    anchor: str,
    min_count: int = DEFAULT_MIN_COUNT,
) -> dict[str, Any]:
    """Describe one ``obsm`` frame.

    Args:
        frame (pl.DataFrame): The time-series frame.
        obs (pl.DataFrame): The cohort's ``obs`` (for the keys and the anchor).
        primary_key (str): Primary key column.
        anchor (str): ``obs`` column the record times are measured from.
        min_count (int): Smallest count published.

    Returns:
        dict[str, Any]: Columns and dtypes, rows per observation, hours from
        the anchor and summaries of ``value`` and ``value_unit``.
    """
    entry: dict[str, Any] = {
        "n_rows": frame.height,
        "columns": {name: str(dtype) for name, dtype in frame.schema.items()},
        "rows_per_observation": _rows_per_observation(
            frame, obs[primary_key], primary_key, min_count
        ),
        "anchor": anchor,
        "hours_from_anchor": _hours_from_anchor(
            frame, obs, primary_key, anchor, min_count
        ),
    }
    for column in ("value", "value_unit"):
        if column in frame.columns:
            entry[column] = summarise_column(frame[column], min_count=min_count)
    return entry


def build_codebook(
    obs: pl.DataFrame,
    obsm: Mapping[str, pl.DataFrame],
    *,
    primary_key: str,
    anchor: str,
    min_count: int = DEFAULT_MIN_COUNT,
    concept_versions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the codebook of a cohort's ``obs`` and ``obsm``.

    Args:
        obs (pl.DataFrame): One row per observation.
        obsm (Mapping[str, pl.DataFrame]): Time-series frames by variable.
        primary_key (str): Primary key column of `obs`.
        anchor (str): ``obs`` column the ``obsm`` record times are measured from.
        min_count (int): Smallest count published.
        concept_versions (Mapping[str, Any] | None): ``Cohort.concept_versions``;
            each variable's concept, source and version are copied in.

    Returns:
        dict[str, Any]: ``{"min_count", "n_observations", "obs", "obsm"}``.
    """
    versions = concept_versions or {}

    def provenance(name: str) -> list[dict[str, Any]] | None:
        records = versions.get(name)
        if not records:
            return None
        keys = ("source", "taxonomy", "name", "concept_id", "version")
        return [{k: r.get(k) for k in keys if k in r} for r in records]

    obs_entries = {}
    for name in obs.columns:
        obs_entries[name] = summarise_column(obs[name], min_count=min_count)
        if (concept := provenance(name)) is not None:
            obs_entries[name]["concept"] = concept

    obsm_entries = {}
    for name, frame in obsm.items():
        obsm_entries[name] = summarise_frame(
            frame, obs, primary_key=primary_key, anchor=anchor, min_count=min_count
        )
        if (concept := provenance(name)) is not None:
            obsm_entries[name]["concept"] = concept

    return {
        "min_count": min_count,
        "primary_key": primary_key,
        "n_observations": obs.height,
        "obs": obs_entries,
        "obsm": obsm_entries,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _fmt_quantiles(quantiles: Mapping[str, float] | None) -> str:
    if not quantiles:
        return ""
    return " / ".join(_fmt(v) for v in quantiles.values())


def _fmt_counts(counts: Mapping[str, Any], limit: int = 12) -> str:
    shown = [f"{level}: {n}" for level, n in counts.items() if n != SUPPRESSED]
    n_suppressed = sum(1 for n in counts.values() if n == SUPPRESSED)
    text = ", ".join(shown[:limit])
    if len(shown) > limit:
        text += f", … ({len(shown) - limit} more)"
    if n_suppressed:
        text += f" ({n_suppressed} levels suppressed)"
    return text


def _describe(entry: Mapping[str, Any]) -> str:
    if "quantiles" in entry:
        return _fmt_quantiles(entry["quantiles"])
    if "quantiles_hours" in entry:
        return f"hours: {_fmt_quantiles(entry['quantiles_hours'])}"
    if "levels" in entry:
        return _fmt_counts(entry["levels"])
    if "months" in entry:
        months = [m for m, n in entry["months"].items() if n != SUPPRESSED]
        return f"{min(months)} … {max(months)}" if months else ""
    return ""


def _obs_rows(name: str, entry: Mapping[str, Any]) -> list[str]:
    row = (
        f"| `{name}` | {entry['dtype']} | {entry['kind']} | {entry['n']} | "
        f"{_fmt(entry['pct_missing'])} | {entry['n_unique']} | {_describe(entry)} |"
    )
    rows = [row.replace("\n", " ")]
    for field, sub in (entry.get("fields") or {}).items():
        rows.extend(_obs_rows(f"{name}.{field}", sub))
    return rows


def codebook_markdown(codebook: Mapping[str, Any]) -> str:
    """Render a codebook as Markdown, for people and coding agents.

    Args:
        codebook (Mapping[str, Any]): A result of :func:`build_codebook`.

    Returns:
        str: The Markdown document.
    """
    k = codebook["min_count"]
    lines = [
        "# Codebook",
        "",
        (
            f"{codebook['n_observations']} observations (`{codebook['primary_key']}`). "
            f"No patient-level values: counts below {k} are suppressed, numeric columns "
            "show p1 / p25 / p50 / p75 / p99 (p25 / p50 / p75 for small n), datetimes the first … last month."
        ),
        "",
        "## obs",
        "",
        "| column | dtype | kind | n | % missing | n unique | distribution |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entry in codebook["obs"].items():
        lines.extend(_obs_rows(name, entry))

    lines += ["", "## obsm", ""]
    for name, entry in codebook["obsm"].items():
        rows = entry["rows_per_observation"]
        lines += [
            f"### `{name}`",
            "",
            (
                f"- rows: {entry['n_rows']}, observations with rows: "
                f"{rows['n_with_rows']} ({_fmt(rows['pct_with_rows'])} %), rows per "
                f"observation: {_fmt_quantiles(rows['quantiles'])}"
            ),
            (
                f"- hours from `{entry['anchor']}`: "
                f"{_fmt_quantiles(entry['hours_from_anchor'])}"
            ),
            "- columns: "
            + ", ".join(f"`{c}` {t}" for c, t in entry["columns"].items()),
        ]
        for column in ("value", "value_unit"):
            if column in entry:
                lines.append(f"- {column}: {_describe(entry[column])}")
        if "concept" in entry:
            lines.append(f"- concept: {json.dumps(entry['concept'], default=str)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_codebook(
    codebook: Mapping[str, Any], output_dir: str | PathLike[str]
) -> tuple[Path, Path]:
    """Write ``codebook.md`` and ``codebook.json`` into `output_dir`.

    Args:
        codebook (Mapping[str, Any]): A result of :func:`build_codebook`.
        output_dir (str | PathLike[str]): Target directory, created if missing.

    Returns:
        tuple[Path, Path]: The Markdown and JSON paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out / "codebook.md", out / "codebook.json"
    md_path.write_text(codebook_markdown(codebook), encoding="utf-8")
    json_path.write_text(json.dumps(codebook, indent=2, default=str), encoding="utf-8")
    return md_path, json_path
