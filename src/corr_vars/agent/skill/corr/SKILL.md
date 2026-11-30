---
name: corr
description: Build clinical study cohorts on the CORR platform with corr-vars (corr_vars, Cohort). Use when turning a study protocol into extraction or analysis code, looking up CORR concepts (variables), reading a cohort codebook, or reviewing code that uses corr_vars.
---

# Building a CORR study

A study turns a protocol into a `Cohort`: one row per observation in
`cohort.obs`, one time-series frame per dynamic variable in `cohort.obsm`.
Variables ("concepts") are versioned definitions served by the CORR Concepts
API and referenced by name: `cohort.add_variable("blood_lactate")`.

## Recommended loop

Patient-level data exist only on the data server (the machine with access to
the source database). The usual setup:

1. **Laptop**: you write `extraction/` and `analysis/` code (study made with
   `corr init`).
2. `corr push` copies the code to the server (`corr.toml` `[server]`).
3. **The user** runs it on the server. Print the exact commands, e.g.
   `ssh <host>`, `cd <path>` (both from `corr.toml`), `python -m extraction.main`.
4. Extraction ends by writing `output_agg/codebook.md` (or run
   `corr codebook output/cohort.corr3`).
5. `corr pull` fetches `output_agg/` only. Read `codebook.md` (dtypes,
   missingness, distributions, units), write the analysis, repeat.
   Counts below `min_count` are hidden: "(2 levels suppressed)" with no
   counts means a level is rare, not that the column is empty.

This loop is a recommendation, not a prerequisite. In a repo without
`corr.toml`, ask the user for the Concepts API project and pass `--project`;
follow the existing layout of the study.

## Rules

1. **Discover concepts before writing code.** Never guess a name: a wrong one
   fails at runtime, after a slow load. Use `corr concepts search <term>` and
   `corr concepts show <name>` (definition, units, caveats). Build a
   protocol item → concept table in `AGENTS.md`, and list protocol items
   without a concept: the study author must know. See
   [references/concept-discovery.md](references/concept-discovery.md).
2. **The installed source is the API reference**, not memory and not old
   notebooks. Find it with
   `python -c "import corr_vars; print(corr_vars.__file__, corr_vars.__version__)"`
   (usually `.venv/lib/python3.*/site-packages/corr_vars/`). Read
   `core/cohort.py` (`Cohort`), `sources/local_datasource/extract.py`
   (`NativeStatic` and the aggregation DSL) and
   `definitions/typing.py` (time offsets) before using an argument.
3. **The code runs on the server, not here.** Do not try to reach the
   database from the laptop. Develop logic against the public, fully synthetic
   `charite_demo` source. When you hand over code that has not run, say so
   and list what is unverified.
4. **`output/` vs `output_agg/`.** Patient-level results (`*.corr3`,
   checkpoints, row-level tables) go to `output/` and stay on the server.
   `output_agg/` holds only aggregated results (codebook, tables, figures);
   check small cells. Copying patient-level data off the server is not
   recommended.
5. **The protocol decides.** Take every threshold, unit and window from it.
   A TBD is a question for the user, not a value to invent. Record every
   deviation in `config.py` and under Decisions in `AGENTS.md`.
6. **Verify units against the data** (`value_unit` and the distribution in the
   codebook), not against assumptions.

## Commands

| Command | Does |
|---|---|
| `corr concepts search <term>` | search names, description and docs, like the browser |
| `corr concepts show <name>` | docs, caveats, per-source `json` and `py` |
| `corr codebook <file.corr3> [-o output_agg]` | privacy-safe codebook |
| `corr push` / `corr pull` (`--dry-run`) | code to the server / `output_agg/` back; push asks before deleting server-only files; without a terminal it keeps them, `--yes` deletes them |
| `corr login` | store the API key in `~/.config/corr/.env` |
| `corr skill install [dir]` | refresh this skill after a corr-vars upgrade |

In Python: `cohort.codebook("output_agg")`.

## References

- [references/study-code.md](references/study-code.md): layout, steps,
  `config.py`, checkpoints. Read before writing study code.
- [references/concept-discovery.md](references/concept-discovery.md): API,
  CLI, `doc_status`, offline names.
- [references/dsl.md](references/dsl.md): `select=`, `where=`, `tmin`/`tmax`,
  `operation=`.
- [references/gotchas.md](references/gotchas.md): traps, version notes.
- [references/auth.md](references/auth.md): API key and project.
