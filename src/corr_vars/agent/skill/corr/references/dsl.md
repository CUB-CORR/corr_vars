# The mini-DSL

Check the installed source (`sources/local_datasource/extract.py`,
`definitions/typing.py`) when in doubt; this page describes current corr-vars
and notes where 2.0.x differs.

## `select=` — aggregation (`NativeStatic`)

```python
from corr_vars.sources.charite_demo import NativeStatic  # or your source's

cohort.add_variable(NativeStatic(
    var_name="worst_lactate_pre_t0",
    select="!max value",
    base_var="blood_lactate_combined",
    tmin=(cohort.t_eligible, "-48h"),
    tmax=cohort.t_eligible,
))
```

| Directive | Meaning |
|---|---|
| `!first <cols>` / `!last <cols>` | first / last row by `recordtime` |
| `!min` `!max` `!mean` `!median` `!sum` `!std` `!count` | standard aggregations |
| `!any` | any non-null row exists; no rows → `False` |
| `!perc(75) value` | percentile |
| `!closest(col[, offset[, tolerance]]) <cols>` | value nearest a timestamp column; `!closest(t0, 0, 2h 3h)` = 2 h before to 3 h after |
| `!sum_interval <cols>` | duration-weighted sum over `[recordtime, recordtime_end]` ∩ window; needs `recordtime_end`. Use it for the dose given in a window |
| no `!` | plain column selection, e.g. `"recordtime, value"` |

Older notebooks hand-roll `!sum_interval` (`medication_in_interval`); don't copy that.

## `where=` — filtering

Magic filters (`!isin`, `!startswith`, `!endswith`) or plain SQL (anything not
starting with `!`, run through `pl.sql_expr`).

**Version note.** In corr-vars **2.0.x** magic filters with a list argument
(`!startswith(value, ['N18.4', 'N18.5'])`) are broken and fail silently: the
list is split into characters, so `N39.0` or `4A2` match too. Fixed in 2.1.0.
Concept definitions and old notebooks written against 2.0.x may over-match. On 2.0.x, or whenever unsure,
use plain SQL:

```python
where = " OR ".join(f"value LIKE '{p}%'" for p in prefixes)
where = "value < 90"
```

Print the clause and test it on a toy frame before a long extraction.

## `tmin` / `tmax` — time anchors

```python
tmin = "icu_admission"                  # an obs column
tmin = ("icu_admission", "-48h")        # (column, offset)
tmax = cohort.t_eligible                # t_eligible / t_outcome are column names
tmin = None                             # unbounded
```

Offset: optional sign, then `<digits><unit>` chunks, units
`ns us ms s m h d w mo q y`, chainable (`"1d12h"`). **`m` is minutes, `mo`
months.** `"-90min"` is rejected: write `"-90m"`. In a `requires={}` block `"inherit"` means "same window as the
parent"; `None` there means unbounded.

The offset pattern is `corr_vars.definitions.typing.TIME_ANCHOR_DELTA_PATTERN`;
validate config windows against it (`common.preflight()`).

## `operation=` — include / exclude

Rendered as `pl.sql_expr(f"{var_name} {operation}")`, or pass a `pl.Expr`:

```python
cohort.include(variable="age_on_admission", operation=">= 18",
               operations_done="Age >= 18 years", label="Adults")
cohort.exclude(variable="any_rrt", operation="== True",
               operations_done="RRT before t0", label="RRT")
cohort.exclude(variable="icu_admission", operation=pl.col("icu_admission") > cutoff,
               operations_done="Admitted after the data cutoff", label="Cutoff")
```

Write `"== True"`: the docstring says a bare `"True"` is converted, the code
does not do it.
