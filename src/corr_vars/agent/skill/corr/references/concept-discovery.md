# Concept discovery

There is no local list of the concept names of an API-served source: its
definitions are served by the Concepts API. A guessed name raises
`VariableNotFoundError` / `ConceptNotFoundError` at runtime. Discover first,
then write code.

## The API (default)

The endpoint of a source comes from the routing table shipped with corr-vars
(`corr_vars/concepts/routing.toml`); `Cohort(concepts_api_url=...)` and
`corr ... --url` override it. `charite_demo` and `reprodicu` use the public demo
API `https://demo-concepts.corr.icu/api`. Every concept read needs a project.

```shell
corr concepts search lactate              # name, types, sources, doc_status, excerpt
corr concepts search "base excess" --status "Publication ready" --type laboratory
corr concepts search sodium --json        # raw page incl. facets
corr concepts show blood_lactate          # docs, caveats, per-source json + py
corr concepts show blood_lactate --project other-project
```

`search` works like the concept browser: it matches names (ignoring
separators, with a small typo budget), the description and the clinical,
implementation and caveat docs, ranked by relevance. It does not search the
`json` / `py` definitions. It prints at most `--limit` rows (default 50, max
200) and says when there are more.

`show` prints each source's `json` and `py`. `py_locked: true` means the key
lacks the permission to read the code; ask the user, don't guess it.

The per-source definition (`sources.<source>.json`) shows the source table,
`where`, cleaning bounds and `requires` (dependencies): the best place to learn
units and semantics.

From Python:

```python
from corr_vars.concepts import ConceptsApiClient
from corr_vars.concepts.spec import parse_version_selector

client = ConceptsApiClient("https://demo-concepts.corr.icu/api", project="demo")
client.search("lactate")["rows"]                           # like the browser
client.list_concept_names("corr_v1", source="charite_demo")  # ["corr_v1/blood_sodium", ...]
client.get_concepts("corr_v1", "blood_lactate", parse_version_selector("latest"))
```

`list_concept_names` returns taxonomy-qualified names; strip `corr_v1/` before
`add_variable`. `client.search` and `corr concepts` exist from corr-vars 2.2;
on older versions call `GET /concepts/table?q=<term>&project=<p>`
with `Authorization: Bearer <key>`.

HTTP errors: 401 invalid key · 422 missing project · 404 unknown project *or*
unknown concept (check the project first) · 403 missing permission or CORR
license.

## Reading `doc_status`

| Value | Meaning |
|---|---|
| `Publication ready` | curated and validated; prefer these |
| `Publication ready (Later refinement)` | usable |
| `Working concept; validation needed` | exists; verify before relying on it |
| `Revision needed (Git)` / `(clinically)` | known issues |
| `Concept requested` | **does not exist yet**; extraction returns nothing |
| `Deprecated` | do not use |
| empty | auto-generated, uncurated: often perfectly usable |

Empty does not mean unusable, and a name existing does not mean it has data.
Read `doc_caveats`: some scores are documented by clinicians rather than
calculated.

## An export of all concepts

The user may hand you a spreadsheet export of all concepts (name, types,
`doc_status`, `doc_caveats`, per-source config). It is fast and greppable but a
snapshot that may miss live concepts. Spot-check everything load-bearing with
`corr concepts show`.

## Offline and demo

`local_datasource` is pinned local: it needs no network and no key, and reads
its definitions from its bundled `mapping/vars.json`. `charite_demo` is public,
fully synthetic data served by the demo Concepts API with a public key; use it
to develop pipeline logic:

```python
from corr_vars import Cohort

cohort = Cohort(
    obs_level="icu_stay",
    sources={"charite_demo": {}},
    project="demo",
    api_key="cak_demo_0d2b53ac",  # public demo key
)
```

`corr_vars.sources.charite_demo.mapping.ALL_VAR_NAMES` lists its concept names;
it is fetched from the API and needs `CORR_CONCEPTS_PROJECT` and a key.
