# API key and project

## The key

One file per user, not per study: `~/.config/corr/.env` (mode 600) with

```
CORR_CONCEPTS_API_KEY=...
```

`corr login` prompts for the key, checks it against the API and writes the
file; `corr init` does the same when no key is found. The same file goes in the
user's home on the server. It never sits in a study directory and is never
pushed or committed. Never ask the user to paste the key into the chat or into
code.

`ConceptsApiClient` (and so `Cohort`) looks for the key in this order:

1. `Cohort(api_key=...)`,
2. the `CORR_CONCEPTS_API_KEY` environment variable,
3. `~/.config/corr/.env` (`$XDG_CONFIG_HOME/corr/.env`),
4. the legacy `CORR_API` variable, with a deprecation warning.

corr-vars does not call `load_dotenv()`, and **versions before 2.2 read
neither the file nor `CORR_API`**: there, pass `api_key=` or export
`CORR_CONCEPTS_API_KEY`.

## The project

`Cohort(project="...")` is required for every API-served source and has no
environment fallback. In a study it comes from `corr.toml` (`config.PROJECT`).
`CORR_CONCEPTS_PROJECT` is read only by the `ALL_VAR_NAMES` listings and as
the last fallback of the `corr concepts` commands.

## When it is checked

`Cohort(...)` authenticates at construction (one `GET /projects`), so a bad key
or an unknown project fails immediately. A cohort of only pinned-local sources
(`local_datasource`) needs neither. `Cohort.load()` needs no credentials: archives never store a key.
