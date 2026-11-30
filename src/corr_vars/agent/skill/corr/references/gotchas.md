# Gotchas

| # | Trap |
|---|---|
| 1 | `save()` always writes `.corr3`; `.corr2` gives a warning and writes `.corr3`. `load()` reads both. |
| 2 | `cohort.tableone` is a property: `cohort.tableone()` raises `TypeError`. Use `cohort.to_tableone(...)` for options. Same for `figureone` / `to_figureone()`. |
| 3 | `add_inclusion` / `add_exclusion` raise `NotImplementedError`. Use `include` / `exclude` / `include_list` / `exclude_list`. |
| 4 | Import `NativeStatic` from the source package (`corr_vars.sources.charite_demo`, `corr_vars.sources.local_datasource`). `corr_vars.sources.aggregation` does not exist. |
| 5 | `Cohort(project=...)` is required for API-served sources and has no environment fallback. |
| 6 | No local concept list for API-served sources: discover names (concept-discovery.md). |
| 7 | `reprodicu` and `charite_demo` are served by the demo Concepts API (`https://demo-concepts.corr.icu/api`); other sources by the endpoint in `routing.toml` or `Cohort(concepts_api_url=...)`. |
| 8 | A source's settings (`sources={"<source>": {...}}`) are documented in its `config.py` (`DEFAULTS`); unknown keys only log a warning. |
| 9 | Some scores are documented by clinicians rather than calculated: read `doc_caveats`. |
| 10 | `cohort.obs` often cannot be written to CSV: `*_detail` structs and list columns are nested (`ComputeError: CSV format does not support nested data`). Keep the `.corr3`; treat CSV as best-effort and never let it abort a pipeline. |
| 11 | A `.corr3` needs no credentials to load: split slow extraction from fast analysis. |
| 12 | Magic `where` filters with lists are broken in 2.0.x (dsl.md); `"-90min"` is rejected, write `"-90m"`. Check `corr_vars.__version__`. |
| 13 | Older study notebooks are not specifications. They show intent (which concepts a clinician chose) but predate the current API and may take shortcuts the protocol does not allow. Diff their logic against the protocol. |
| 14 | `set_t_eligible(col, drop_ineligible=True)` (the default) drops observations without a value in `col`. Pass `drop_ineligible=False` and exclude explicitly if the flowchart should show it. |
