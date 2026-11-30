# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.2.0] - unreleased

### Added

- **`corr` command line** for building a study with a coding agent while
  patient-level data stay on the data server:
  - `corr init DIR --host HOST` scaffolds a study from the packaged template
    (orchestrated, checkpointed extraction; analysis from
    `output/cohort.corr3`; `config.py` as the single source of truth;
    `corr.toml` with the Concepts API project, the data source and the
    server). The study depends on `corr-vars>=2.2` from PyPI.
  - `corr init DIR --demo` scaffolds a local-only study on the public
    `charite_demo` data and the demo Concepts API, with the public demo key in
    `corr.toml`, so it runs without a login.
  - `corr login` checks a Concepts API key and stores it in
    `~/.config/corr/.env` (mode 600).
  - `corr skill install [DIR]` copies the packaged `corr` agent skill to
    `DIR/.claude/skills/corr/`.
  - `corr concepts search TERM` searches like the concept browser (names,
    description and documentation; `--status`, `--type`, `--only-source`,
    `--limit`, `--json`); `corr concepts show NAME` prints the documentation
    and the per-source `json` and `py`.
  - `corr codebook FILE.corr3` writes the privacy-safe codebook of a saved
    cohort.
  - `corr push` / `corr pull` copy the study code to the server and fetch
    `output_agg/` back (rsync). Push lists files that exist only on the server
    and deletes them only on confirmation or with `--yes`; pull fetches
    `output_agg/` only.
- **`corr` agent skill** (`corr_vars/agent/skill/corr/`), shipped as package
  data: the push/codebook/pull loop, concept discovery, the aggregation DSL,
  study-code practices and gotchas.
- **`Cohort.codebook(output_dir=None, *, min_count=10)`** and
  `corr_vars.core.codebook`: types, missingness and coarse distributions of
  `obs` and `obsm` without patient-level values, as `codebook.md` and
  `codebook.json`.
  - Counts below `min_count` are suppressed, and rare levels are not named:
    `levels` holds only levels with at least `min_count` values and
    `n_levels_suppressed` counts the others. Suppression is complementary, so
    the total minus the published counts does not reveal a small count.
  - No minimum or maximum. Percentiles are nearest-rank (observed values) and
    each is published only with at least `min_count` values on each side.
  - Numeric columns with at most 10 distinct values get `levels` instead of
    percentiles. ID-like and free-text columns, and dates of birth, show
    dtype and missingness only. Datetimes show `quantiles_month` and `years`.
  - `obsm` frames are summarised over the observations in `obs` only: rows per
    observation, hours from `t_eligible` and the `value` / `value_unit`
    distribution.
- `ConceptsApiClient.search()` searches like the concept browser
  (`GET /concepts/table`, with `doc_status` / source / type filters).
  `SourceConcept.py_locked` flags a `py` snippet the key may not read.
- The Concepts API key is also read from `~/.config/corr/.env`
  (`$XDG_CONFIG_HOME/corr/.env`), after `api_key=` and
  `CORR_CONCEPTS_API_KEY` (`corr_vars.concepts.credentials`).

### Deprecated

- The `CORR_API` environment variable is still read as the last fallback for
  the Concepts API key, with a `FutureWarning`. Use `corr login` or
  `CORR_CONCEPTS_API_KEY`.

[2.2.0]: https://github.com/CUB-CORR/corr_vars/compare/v2.1.1...HEAD
