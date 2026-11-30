# Study code

Learned from real studies. `corr init` scaffolds this layout;
in an existing study, follow its layout and move it towards this one only when
asked.

```
my-study/
├── corr.toml           # study name, Concepts API project, server host + path
├── pyproject.toml      # depends on corr-vars from PyPI
├── AGENTS.md           # question, protocol summary, concept table, decisions, TBDs
├── config.py           # every threshold / window / code list / path
├── common.py           # helpers shared by extraction and analysis
├── plausibility.toml   # {column = [lo, hi]}
├── protocol/
├── extraction/         # main.py + s01_….py, s02_….py, …
├── analysis/           # main.py + a01_….py, …
├── exploration/        # scratchpad; nothing imports from it
├── output/             # patient-level, server only, git-ignored
└── output_agg/         # aggregated, transferable
```

Run every script from the study root as a module:
`python -m extraction.main`, `python -m analysis.main`.

## Do

1. **Orchestrator + steps.** `extraction/main.py` holds an ordered `STEPS`
   list. Every step module exposes `run(cohort, cfg, log) -> cohort` and
   nothing else public. One step = one protocol section: cohort build / t0,
   inclusion, exclusion, exposure, outcomes, confounders, baseline covariates.
   Step files are importable identifiers that still sort: `s01_cohort_build.py`.
2. **Checkpoints.** `extraction/main.py` saves `output/checkpoint_NN.corr3`
   after each step; `--from NN` resumes from checkpoint NN-1, `--stop-after NN`
   stops early, `--no-checkpoint`, `--log-level`. Extraction is slow; never
   lose a run to a late error.
3. **`config.py` is the single source of truth**: every threshold, window,
   code list, concept name and output column name. Each constant has a
   comment with protocol section, unit and any deviation
   (`# protocol: > 18; implemented >= 18 by study decision`). Unit conversions
   are computed, not typed: `LACTATE_MIN = 2.0 * 9.008  # mmol/L -> mg/dL`.
   `config.py` reads the project from `corr.toml`.
4. **Windows** are `(start_offset, end_offset)` tuples relative to t0 in
   `config.py`, named `*_WINDOW`, `None` meaning "at t0". One helper
   (`common.window(anchor, offsets)`) turns them into `tmin` / `tmax`.
   Adjacent windows must not overlap: `("-24h", "-1s")` before an exposure
   window that starts at t0.
5. **Preflight** (`common.preflight()`) validates every `*_WINDOW` against the
   library's own offset pattern before the extraction starts.
6. **Every `include` / `exclude` has `operations_done` and a short `label`**
   (flowchart), and logs the remaining n afterwards. A protocol criterion that
   cannot be implemented stays in `config.py` as a switched-off flag with the
   reason (`EXCLUDE_KETOACIDOSIS = False  # concept flagged 'Revision needed'`),
   so the gap stays visible. Never drop one silently.
7. **`Cohort(..., load_default_vars=False)`**, then `cohort.load_default_vars()`
   after the filters.
8. **Keep exclusion flags as obs columns** after excluding, so Table 1 can
   describe them.
9. **Verify units against the data.** Check `value_unit` and the distribution
   in the codebook; record the evidence in the config comment. (One study
   found lactate in mg/dL, which made a ">= 2 mmol/L" criterion a no-op.)
10. **Plausibility limits in `plausibility.toml`**: out-of-range values become
    missing (never clipped), every removal is logged
    (`common.apply_plausibility`). Variables that define eligibility are not
    guarded.
11. **Freeze the data**: `DATA_CUTOFF` in `config.py`, applied as an exclusion
    step, so a re-extraction does not silently add patients.
12. **Rationale** lives in `AGENTS.md` (Decisions); module docstrings point
    there.
13. **Analysis needs no credentials**: it reads `output/cohort.corr3` with
    `Cohort.load()`. `analysis/main.py` has `--cohort`, `--only NN`,
    `--stop-after NN`, and writes only to `output_agg/`.
14. **Small commits**, one change each.

## Don't

1. Numbered file names that are not importable (`01_cohort_build.py`) and the
   `importlib` / `sys.path` hacks they force.
2. A `config.py` or `utils.py` per folder. One root `config.py`, one
   `common.py`.
3. PEP 723 script headers next to a project environment. One `pyproject.toml`.
4. Copying `cohort.corr3` to the laptop. Only `output_agg/` comes back.
5. A custom API key variable plus `os.environ.setdefault(...)`. The key lives
   in `~/.config/corr/.env` (see auth.md).
6. A hand-written codebook script. Use `cohort.codebook()`; only the clinical
   definitions remain manual.
7. Run status in docstrings ("this script has NOT been executed"): it goes
   stale. Say it in your handover instead.
8. Numbered steps or a `main.py` in `exploration/`. Anything worth keeping
   moves to `analysis/`.

## Struct companion columns

Some concepts add a `*_detail` struct next to the scalar
(`elix_total_vw_ext_detail`, `sofa_score_imputed_detail`). Check for one
before rebuilding the components of a score by hand:
`cohort.obs.unnest("sofa_score_imputed_detail")`.
