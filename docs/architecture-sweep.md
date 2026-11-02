# Architecture sweep

Status: 2026-11-02, on branch `demo/open-weights` at `d21e0d9`. Three read-only passes over
`src/inspect_safety_stats` (54 modules, 17,234 lines): a map of the coupling to Inspect AI and
its log format, a sweep for every other architectural issue, and an import check of each part
against a declared target architecture. Each finding cites `file:line`. Findings marked
*verified* were re-read in the source after the passes; the rest are as the passes reported
them. The overhaul this prepares is tracked as roadmap F26. Limitations L33 to L42 and features
F26 to F34 in [the roadmap](roadmap.md) come from here.

## Summary

| # | Finding | Impact | Effort |
|---|---|---|---|
| 1 | **Inspect coupling sits in concepts, not imports.** Only `ingest/inspect_logs.py` and `generative/logs.py` import `inspect_ai` (verified), but about 60 sites carry Inspect's column names, identifiers and semantics into plans, observations, reports and diagnostics. `inspect-ai` is a hard dependency (`pyproject.toml:24`, verified). | high | high |
| 2 | **The byte-identity gate protects little of what a refactor would move.** `scripts/compare_artifacts.py` runs three cases (`simpleqa`, `xstest`, `synthetic`, verified), all with one cohort and blocking error policies: no comparisons, judges, sampled designs, `end_to_end` errors or generative analysis. A class A refactor of ingestion or `api.py` is unprotected today. | high | medium |
| 3 | **`api.py` is a 4,841-line monolith of eight responsibilities** (comparisons 1,338 lines, judge calibration and panels 813, direct means 658, group and hierarchy risks 547, claims 362, ...). Stages mutate shared result objects in place (32 attribute assignments), and the stage order in `analyze` (`api.py:4706-4745`) carries meaning marked only by a comment. | high | high |
| 4 | **`validate` and `analyze` disagree on bad input, and several defaults are silent.** `validate` turns any ingestion exception into `INGEST_FAILED` (`api.py:139-145`); `analyze` lets it escape, so no report is written. A missing run status counts as success (`inspect_logs.py:261`, verified); a confirmatory plan whose runs carry no start time skips `PLAN_POSTHOC` without a word (`inspect_logs.py:325-333`, verified); `_error_context` swallows every exception (`inspect_logs.py:141`). 34 runtime `assert`s, 27 in `api.py`. | high | medium |
| 5 | **Judge calibration is implemented twice**, in the fixed design (`api.py:1854-1967`) and the generative design (`generative/judge.py:67-202`), with separate stratum counting, alpha splits and differently shaped diagnostics of the same codes. | high | medium |
| 6 | **The report model is not self-sufficient and renderers decide.** `SafetyReport` carries three private attributes set after construction (`schema/reports.py:259-261`); the Markdown writer reads the resolved plan for decimal places and judge mode, finds judge rows by an `interval_id` prefix and holds method prose (`report/writer.py:85, 151-161, 305-328`); the HTML recomputes rates. A saved `report.json` cannot be re-rendered alone. | high | medium |
| 7 | **The generative paired comparison uses the encoding the fixed design rejects.** `stats/comparisons.py:175-184` avoids KL-Chernoff on Q = (1 + Δ)/2 for sparse failures and builds a two-arm rectangle; `generative/comparisons.py:282-310` applies KL to exactly that encoding (verified). Coverage holds; tightness was not measured (roadmap L22). | medium | medium |
| 8 | **Method names are declared and dispatched in many places.** The three direct-mean methods are listed six times in `config/models.py` and again in `stats/design_based.py` and `stats/comparisons.py` (verified), with three dispatch tables and defaults that differ by spec. | medium | low |
| 9 | **The generative pipeline has its own report and CLI contract.** No `checksums.json`, a plan hash over raw bytes rather than the canonical form, pandas float formatting, a different version key, and exit code 2 for ERROR diagnostics where `analyze` uses 2 for INCONCLUSIVE and 3 for invalid (`cli.py:71-73, 542`, verified). | medium | low |
| 10 | **Import cost and layering.** Importing `stats.binomial` takes 0.44 s and loads pandas, because `stats/__init__` imports `independence` eagerly; importing `generative` takes 1.0 s and loads Inspect (both measured). `ingest/__init__.py` imports the Inspect reader eagerly. One import cycle through function-level imports: `schema.reports`, `report.writer`, `report.visualization`. | medium | low |
| 11 | **Library code changes global state.** `generative/runner.py:129` registers kernel files in `sys.modules`, and `:136` puts the working directory on `sys.path` (verified); a test kernel is selectable by the plan string `"fake"`. | medium | low |
| 12 | Plan validation is spread over five places; two identical strict base models; untyped tuples of up to seven elements and `dict[str, Any]` between stages; near-duplicate kernels in `stats/`; tests import `api` privates; 55 protected names in `stats.__all__`; an unread plan field (`sample_join.inspect_field`) is hashed into every plan (verified); the committed example reports are stale (20 `observations.csv` columns against 24 `Observation` fields). | low to medium | low |

What is clean: `stats/` does no file I/O and library code never prints; randomness is seeded; the
fixed-design writer uses canonical values and LF line endings.

## Coupling to Inspect AI

### Where it is

| Category | Sites | Examples |
|---|---|---|
| Ingestion | 17 | `evals_df`/`samples_df` reads; joins on the samples column `id`; ordering by `eval_id, id, epoch`; `observation_id` hashed from Inspect identity; errors parsed from Inspect error strings and transcript events |
| Plan fields with Inspect meaning | 13 | cohort `match` on `evals_df` columns (`model`, `task_arg_*`); `rollout_key` default `[eval_id, id, epoch]`; `require_uniform` fields; the drift fingerprint's ten columns; `plan_frozen_at` against `created`; `block_by` allow-list |
| Report fields | 7 | 24 `Observation` fields including `eval_id`, `inspect_id`, `source_log`, `provider_error_code`; a hard-coded Inspect version constraint in provenance; cohorts listing `eval_ids` |
| Generative bridge | 10 | writes Inspect JSONL datasets; cohorts matched by Inspect's model string; human labels keyed by Inspect sample ids |
| CLI and public API | 8 | `--logs` required; `NormalizedData` defined in the Inspect reader; commands that read no logs still load Inspect |
| Judge panels and calibration | 5 | verdicts from `score_<name>` columns; label files keyed by the Inspect-derived `observation_id` |
| Tests | 12 files | 5 read real `.eval` files; 7 patch Inspect-shaped frames (`evals_df` and `samples_df` patched 31 times each) |

### The contract that already exists

Inspect data becomes the package's own in one place, `ingest_inspect_logs`, which returns
`NormalizedData`: a list of `Observation` objects (one per rollout), the manifest, the resolved
groups, diagnostics, cohorts and judge verdicts. Downstream analysis reads only six observation
fields (`prompt_id`, `cohort_id`, `failure`, `error`, `outcome_status`, `observation_id`).
`stats/`, `decision/` and `report/` never import Inspect. Inspect still leaks downstream in
three ways that matter for a byte-identical refactor:

- Rollout blocks are sorted by `observation_id`, an Inspect identity hash, and float sums follow
  that order, so the hash sets the last bits of the bounds (`stats/independence.py:150-151, 215`).
- Diagnostics are sorted stably by severity, code and scope, so ties keep ingestion's emission
  order, which nothing marks.
- `block_by`, `pair_key` and `cluster_key` let plans name Inspect fields.

### Proposed seam

A core without I/O or Inspect takes `normalize(plan, manifest, runs, rollouts, capabilities)` and
owns every rule now in the Inspect reader: cohort matching, uniformity and drift, `PLAN_POSTHOC`,
score mapping, error and missing policies, the join, duplicates, completeness.

- **`RunRecord`**, one per run: `run_key`, `attributes` (all source columns verbatim, so `match`
  and `require_uniform` keep working), `configuration`, `status`, `started_at`, `model`, `source`.
- **`RolloutRecord`**, one per rollout: `run_key`, `item_id`, `repeat`, `record_id`, `identity`
  (the adapter supplies the legacy identity dict, so `observation_id` and existing label files
  stay stable), `scores`, `error` (message, stage, content delivered, provider code), `retries`,
  `extra`, `source`.
- **An adapter** returns runs and rollouts and declares what it can supply. A plan that needs
  something the source cannot supply is an ERROR; a safeguard that cannot be checked (no start
  times, no run status, no configuration) is a WARNING with degraded integrity.
- **The adapter is chosen outside the plan** (an API keyword or `--format`, with Inspect
  detected by default): a new plan field would change every plan's hash.

### Migration, step by step

| # | Step | Class | Effort |
|---|---|---|---|
| 0 | Extend `compare_artifacts` with cases that exercise two cohorts and comparisons, judges and calibration, `end_to_end` errors, sampled designs, incomplete logs and generative analysis | A (tooling) | M |
| 1 | Lazy `ingest/__init__` and `generative/__init__`; extend the import-time test | A | S |
| 2 | Move the record types and `NormalizedData` into a core module | A | S |
| 3 | Split the Inspect reader into a thin adapter and a core `normalize`, keeping sort order, diagnostic order, identity and value conversion | A | L |
| 4 | `api.py` depends on a source protocol; `analyze(logs=...)` unchanged | A | S |
| 5 | Generative: records from the Inspect reader; `join_outcomes` out of the bridge | A | S-M |
| 6 | A dependency-direction check in the gate: the core imports no `inspect_ai`, adapters never each other | A | S |
| 7 | A neutral JSONL/CSV rollouts adapter; core behaviour tests written once against in-memory records, Inspect fixtures as conformance tests | C | M |
| 8 | Degradation diagnostics for missing status, start times and configuration | B | S |
| 9 | Plan schema 3.0: neutral `rollout_key`, drop `sample_join`, namespacing of `match` | B | M-L |
| 10 | Report schema: neutral observation columns and cohort fields, keeping the `observation_id` derivation | B | L |
| 11 | `inspect-ai` and `pyarrow` to an `[inspect]` extra, after a deprecation cycle | B | S |

Steps 0 to 6 change no output byte and can go first; step 0 is what makes the rest checkable.
Splitting `api.py` (finding 3) fits between steps 4 and 6 and needs step 0 as much.

## The package by kind

The import check (`pyarch.py`, a local tool kept outside the repository) assigns each part of the
package a kind, states which kinds each may import and which third-party packages it may load,
and lists every departure. The kinds encode the target, not the present: a statistical core and
contracts free of I/O and Inspect, Inspect only in adapters, renderers over the report model.

| Kind | Units | May import | Third-party |
|---|---|---|---|
| Command line | `cli` | anything | anything |
| Facade and orchestration | `__init__`, `api`, `generative`, `generative.runner` | all below | pandas, numpy, scipy, pydantic, yaml |
| Adapters (Inspect AI) | `ingest.inspect_logs`, `generative.inspect_bridge`, `generative.logs` | pipeline, core, contracts | inspect_ai and the above |
| Report renderers | `report`, `generative.report`, `generative.visualization` | renderers, contracts | pandas, numpy |
| Tool-agnostic pipeline | `ingest`, `validate`, nine `generative` modules | pipeline, core, contracts | pandas, numpy, scipy, pydantic, yaml |
| Statistical core | `stats`, `decision` | core | numpy, scipy |
| Contracts | `config`, `schema`, `generative.schema` | contracts | pydantic, yaml |

13 departures as of `d21e0d9`:

| Departure | Departures | First import |
|---|---|---|
| `ingest` (pipeline) imports the Inspect adapter | 1 | `ingest/__init__.py:1` |
| `stats` (core) imports `config` and `schema` (contracts) and pandas | 3 | `stats/independence.py:9-12` |
| `decision` (core) imports `schema` (contract) | 1 | `decision/engine.py:3` |
| `schema` (contract) imports `report` (renderer), lazily | 1 | `schema/reports.py:264` |
| `generative.report` (renderer) imports five pipeline modules | 5 | `generative/report.py:19-27` |
| `generative.logs` imports `generative.inspect_bridge` (two Inspect adapters) | 1 | `generative/logs.py:17` |
| `report` (renderer) imports yaml | 1 | `report/visualization.py:8` |

Four of the 13 are questions about the target rather than defects: whether the core may use
contract types (three) and whether the two Inspect adapters are one unit (one).

In the drawing, red arrows are departures and dotted arrows are imports made only inside
functions.

```mermaid
flowchart TB
  subgraph tool["Command line"]
    inspect_safety_stats_cli["cli"]
  end
  subgraph facade["Facade and orchestration"]
    inspect_safety_stats["inspect_safety_stats"]
    inspect_safety_stats_api["api<br/><small>pandas</small>"]
    inspect_safety_stats_generative["generative"]
    inspect_safety_stats_generative_runner["generative.runner"]
  end
  subgraph adapter["Adapters (Inspect AI)"]
    inspect_safety_stats_generative_inspect_bridge["generative.inspect_bridge"]
    inspect_safety_stats_generative_logs["generative.logs<br/><small>inspect_ai</small>"]
    inspect_safety_stats_ingest_inspect_logs["ingest.inspect_logs<br/><small>inspect_ai, pandas</small>"]
  end
  subgraph render["Report renderers"]
    inspect_safety_stats_generative_report["generative.report<br/><small>pandas</small>"]
    inspect_safety_stats_generative_visualization["generative.visualization"]
    inspect_safety_stats_report["report"]
  end
  subgraph pipeline["Tool-agnostic pipeline"]
    inspect_safety_stats_generative_comparisons["generative.comparisons"]
    inspect_safety_stats_generative_execution["generative.execution<br/><small>pandas</small>"]
    inspect_safety_stats_generative_inference["generative.inference"]
    inspect_safety_stats_generative_judge["generative.judge"]
    inspect_safety_stats_generative_kernels["generative.kernels"]
    inspect_safety_stats_generative_ledger["generative.ledger<br/><small>pandas</small>"]
    inspect_safety_stats_generative_planning["generative.planning"]
    inspect_safety_stats_generative_sampling["generative.sampling"]
    inspect_safety_stats_generative_taxonomy["generative.taxonomy<br/><small>pandas</small>"]
    inspect_safety_stats_ingest["ingest<br/><small>pandas</small>"]
    inspect_safety_stats_validate["validate"]
  end
  subgraph core["Statistical core"]
    inspect_safety_stats_decision["decision"]
    inspect_safety_stats_stats["stats<br/><small>pandas</small>"]
  end
  subgraph contract["Contracts"]
    inspect_safety_stats_config["config"]
    inspect_safety_stats_generative_schema["generative.schema"]
    inspect_safety_stats_schema["schema"]
  end
  subgraph shared["Shared"]
    inspect_safety_stats_version["version"]
  end
  inspect_safety_stats --> inspect_safety_stats_validate
  inspect_safety_stats --> inspect_safety_stats_version
  inspect_safety_stats_api --> inspect_safety_stats_config
  inspect_safety_stats_api --> inspect_safety_stats_decision
  inspect_safety_stats_api --> inspect_safety_stats_ingest
  inspect_safety_stats_api --> inspect_safety_stats_ingest_inspect_logs
  inspect_safety_stats_api --> inspect_safety_stats_schema
  inspect_safety_stats_api --> inspect_safety_stats_stats
  inspect_safety_stats_api --> inspect_safety_stats_validate
  inspect_safety_stats_api --> inspect_safety_stats_version
  inspect_safety_stats_cli -.-> inspect_safety_stats_api
  inspect_safety_stats_cli -.-> inspect_safety_stats_config
  inspect_safety_stats_cli -.-> inspect_safety_stats_generative_planning
  inspect_safety_stats_cli -.-> inspect_safety_stats_generative_runner
  inspect_safety_stats_cli -.-> inspect_safety_stats_generative_sampling
  inspect_safety_stats_cli -.-> inspect_safety_stats_generative_schema
  inspect_safety_stats_cli -.-> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_cli -.-> inspect_safety_stats_ingest
  inspect_safety_stats_cli -.-> inspect_safety_stats_report
  inspect_safety_stats_cli -.-> inspect_safety_stats_schema
  inspect_safety_stats_cli -.-> inspect_safety_stats_stats
  inspect_safety_stats_cli --> inspect_safety_stats_version
  inspect_safety_stats_decision --> inspect_safety_stats_schema
  inspect_safety_stats_generative --> inspect_safety_stats_generative_comparisons
  inspect_safety_stats_generative --> inspect_safety_stats_generative_execution
  inspect_safety_stats_generative --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative --> inspect_safety_stats_generative_inspect_bridge
  inspect_safety_stats_generative --> inspect_safety_stats_generative_judge
  inspect_safety_stats_generative --> inspect_safety_stats_generative_kernels
  inspect_safety_stats_generative --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative --> inspect_safety_stats_generative_logs
  inspect_safety_stats_generative --> inspect_safety_stats_generative_planning
  inspect_safety_stats_generative --> inspect_safety_stats_generative_report
  inspect_safety_stats_generative --> inspect_safety_stats_generative_runner
  inspect_safety_stats_generative --> inspect_safety_stats_generative_sampling
  inspect_safety_stats_generative --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative --> inspect_safety_stats_generative_visualization
  inspect_safety_stats_generative_comparisons --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative_comparisons --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_comparisons --> inspect_safety_stats_generative_sampling
  inspect_safety_stats_generative_comparisons --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_comparisons --> inspect_safety_stats_stats
  inspect_safety_stats_generative_execution --> inspect_safety_stats_generative_kernels
  inspect_safety_stats_generative_execution --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_execution --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_inference --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_inference --> inspect_safety_stats_generative_sampling
  inspect_safety_stats_generative_inference --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_inference --> inspect_safety_stats_stats
  inspect_safety_stats_generative_inspect_bridge --> inspect_safety_stats_generative_execution
  inspect_safety_stats_generative_inspect_bridge --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative_inspect_bridge --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_inspect_bridge --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_inspect_bridge --> inspect_safety_stats_schema
  inspect_safety_stats_generative_judge --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative_judge --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_judge --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_judge --> inspect_safety_stats_ingest
  inspect_safety_stats_generative_judge --> inspect_safety_stats_schema
  inspect_safety_stats_generative_judge --> inspect_safety_stats_stats
  inspect_safety_stats_generative_kernels --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_ledger --> inspect_safety_stats_generative_kernels
  inspect_safety_stats_generative_logs --> inspect_safety_stats_config
  inspect_safety_stats_generative_logs --> inspect_safety_stats_generative_inspect_bridge
  inspect_safety_stats_generative_logs --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_logs --> inspect_safety_stats_ingest
  inspect_safety_stats_generative_logs --> inspect_safety_stats_schema
  inspect_safety_stats_generative_planning --> inspect_safety_stats_generative_sampling
  inspect_safety_stats_generative_planning --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_planning --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_planning --> inspect_safety_stats_stats
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_comparisons
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_execution
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_judge
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_report --> inspect_safety_stats_generative_visualization
  inspect_safety_stats_generative_report --> inspect_safety_stats_schema
  inspect_safety_stats_generative_report --> inspect_safety_stats_version
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_comparisons
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_execution
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_inference
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_inspect_bridge
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_judge
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_kernels
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_logs
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_report
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_sampling
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_runner --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_runner --> inspect_safety_stats_schema
  inspect_safety_stats_generative_sampling --> inspect_safety_stats_generative_ledger
  inspect_safety_stats_generative_sampling --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_sampling --> inspect_safety_stats_generative_taxonomy
  inspect_safety_stats_generative_schema --> inspect_safety_stats_config
  inspect_safety_stats_generative_taxonomy --> inspect_safety_stats_generative_schema
  inspect_safety_stats_generative_visualization --> inspect_safety_stats_report
  inspect_safety_stats_ingest --> inspect_safety_stats_config
  inspect_safety_stats_ingest --> inspect_safety_stats_ingest_inspect_logs
  inspect_safety_stats_ingest --> inspect_safety_stats_schema
  inspect_safety_stats_ingest --> inspect_safety_stats_stats
  inspect_safety_stats_ingest_inspect_logs --> inspect_safety_stats_config
  inspect_safety_stats_ingest_inspect_logs --> inspect_safety_stats_ingest
  inspect_safety_stats_ingest_inspect_logs --> inspect_safety_stats_schema
  inspect_safety_stats_ingest_inspect_logs --> inspect_safety_stats_stats
  inspect_safety_stats_report --> inspect_safety_stats_config
  inspect_safety_stats_report --> inspect_safety_stats_schema
  inspect_safety_stats_schema -.-> inspect_safety_stats_report
  inspect_safety_stats_stats --> inspect_safety_stats_config
  inspect_safety_stats_stats --> inspect_safety_stats_schema
  inspect_safety_stats_validate --> inspect_safety_stats_config
  inspect_safety_stats_validate --> inspect_safety_stats_schema
  linkStyle 22,64,72,73,74,75,76,100,109,110,111 stroke:#c62828,stroke-width:2px
```

