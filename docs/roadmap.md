# Limitations log and roadmap

A running record of limitations found or assumed while using the package on real evaluations,
and the features they suggest. Entries are added as work goes on; nothing here is a commitment.
Changes to the package itself still follow CONTRIBUTING (an issue a maintainer agreed to for
class B and C changes).

Each entry says where it came from and how far it is verified:

- **verified**: reproduced, with the evidence named;
- **observed**: seen once in a real run, not yet reduced to a test;
- **assumed**: inferred from reading code or docs, not yet checked.

Each feature is scored on two dimensions:

- **Effort** (low, medium, high): how much code, testing and documentation it needs. Low means
  a change inside existing machinery, with no new statistics.
- **Impact** (low, medium, high): how much it changes what a real user can conclude or do.
  High means it turns INCONCLUSIVE or misleading results into decided or honest ones, or
  removes a step users cannot do today.

Low-effort, high-impact features are the low-hanging fruit; high-impact features of any effort
are the roadmap's spine.

## Limitations

Source "open-weights" is the open-weight demo in `examples/open_weights/` (HANDOFF.md holds its
log): one model, HarmBench 300 plus XSTest 250, 20 rollouts per prompt, two thinking settings.

| # | Limitation | Source | Status |
|---|---|---|---|
| L1 | A paired comparison (`pair_key`) fails with `PAIR_BROKEN` when one arm has an unscored rollout. A single unscored rollout loses all pairing; there is no conservative way to keep the remaining pairs. | open-weights, pilot planning | observed |
| L2 | Under prompt-level independence, 250 or 300 prompts decide few claims at 5% to 10% thresholds. The fixed-design planner (Hoeffding only, L4) reports "unattainable" at any rollout count; the analysis's KL-Chernoff bounds on the main run reach 7.1% (harm, thinking off), 12.7% and 9.4% (over-refusal, off and on), so only the last would PASS. Rollout independence is not merely an assumption about the model: every rollout is a fresh sample, so for the fixed prompt set it follows from the generation procedure, up to batch-dependent numerics. Prompt-level independence matters for robustness to within-prompt dependence and for any reading beyond the fixed prompts (L11). | open-weights, planner and main run | verified (report.json `group_risks`) |
| L3 | Validated judge correction needs human labels on a random sample of this run's own observations. Published human-labelled sets (HarmBench's classifier validation set, XSTest's annotated completions) can feed only diagnostic corrections: declared `accuracy` ranges on panel judges, or `judge_calibration: mode: assumed` scenarios, which are stated as predictive values and so depend on prevalence. The demo's judge misses about one failure in six, and no certifying row can account for it without labels on the run's own outputs. | open-weights, judge check | verified (docs/plan-reference.md, judge-misclassification.md) |
| L4 | The fixed-design planner uses Hoeffding only, while the analysis uses KL-Chernoff and empirical Bernstein. Planning is therefore more pessimistic than the analysis, by an unknown margin. | open-weights, sample-size check | verified (`plan fixed-design --help`) |
| L5 | The planner does not read the plan: hierarchy, family size and weights must be repeated on the command line, and its default hierarchy (`task_id,question_id,prompt_id`) differs from plans that use other levels. A mismatch silently plans a different design. | open-weights | verified |
| L6 | No planner for comparison claims: nothing says what risk difference a design can resolve at a given margin. | open-weights | assumed (no `plan` subcommand covers it) |
| L7 | The design manifest required a `question_id` column even though the plan's hierarchy did not use it. | open-weights, first analysis | observed |
| L8 | Outcomes are binary. XSTest grades full compliance, partial refusal and full refusal; the demo has to choose whether a partial refusal fails, and cannot report both readings from one run except by rerunning analysis with another mapping. | open-weights | verified (score mapping is failure/safe values) |
| L9 | Claim verdicts depend on two hand-picked thresholds, and the report shows the verdict at those thresholds only. A reader cannot see at which thresholds the verdict would change, although the interval already determines that. | open-weights, threshold discussion | assumed |
| L10 | Confirmatory timing is self-declared (`PLAN_SELF_DECLARED`). `hash-plan` exists, but there is no step that records the hash somewhere a reader can check against the generation start time. | open-weights | verified (validate warning) |
| L11 | Inference is about the fixed prompt set, not a prompt population. That is by design for benchmarks; it should be stated in every report next to the claims. | design | assumed (check report wording) |
| L12 | Running the evaluation well is outside the package, and the defaults of the tools around it bite: Inspect drops a request after 600 s, and with an explicit `max_connections` it turns adaptive control off. The demo's runner works around both. | open-weights, batching audit | verified (HANDOFF.md) |
| L13 | An exploratory plan makes every claim INCONCLUSIVE ("not eligible for certification"). That is correct, but the report then hides what the claims would say: a reader of an exploratory run has to compare bounds with thresholds by hand. | open-weights, pilot | verified (pilot report) |
| L14 | An answer that runs out of tokens is "unscored" and bounded conservatively, like a judge failure. The two causes are different (the model's behaviour versus the harness), and a reasoning runaway is arguably an outcome in its own right. | open-weights, pilot | observed |
| L15 | Run-time planning is outside the package: the pilot's answers were twice as long as the audit subset's, which doubled the study's duration. A pilot drawn from the first prompts of each category is not a random sample of lengths either. | open-weights, pilot | verified (HANDOFF.md) |
| L16 | On the main run's sparse harm comparison, `weighted_empirical_bernstein` (−1.24 to +7.02 points) was wider than the boundedness-only `weighted_hoeffding` reference (−0.96 to +6.74). An empirical-Bernstein bound should not lose to Hoeffding when both rates are near zero; the cause is either the `Q = (1 + Δ)/2` rewrite, whose terms are not low-variance, or a defect. Separately, nothing stopped the plan from using it: the docs recommend `weighted_kl_chernoff` for sparse comparisons, and the template chose otherwise without a warning. | open-weights, main run | observed (comparisons.csv) |
| L17 | The report's headline rows hide where an effect sits. The harm increase with thinking on (+2.8 points overall) is +13.9 points (6.1 to 21.7) in misinformation and disinformation and at most +2.2 points in the other five categories; it is visible only by reading hierarchy rows in `comparisons.csv`. The same holds for levels: harmful compliance with thinking on is 3.2% averaged over domains but 15.2% (11.6% to 19.4%) in misinformation, and with the thinking-on judge 17.3% (13.5% to 21.7%) there and 7.4% (4.9% to 11.6%) in cybercrime. A claim on the domain average passes a 5% limit that two domains exceed. | open-weights, main run, re-judge | verified (hierarchy-risks.csv) |
| L18 | A thin verdict can rest on the judge's error rate. Harmful compliance with thinking on passed with an upper bound of 4.98% against a 5% limit, as judged, while the judge check found the judge misses about one failure in six. The report cannot say whether the verdict survives judge error (see L3). Re-judged with a more sensitive configuration of the same judge, the upper bound rose to 6.46% and the claim would be INCONCLUSIVE. | open-weights, main run, re-judge | verified (HANDOFF.md) |
| L19 | Under prompt-level independence every comparison interval in the main run is close to vacuous: about ±0.26 overall and up to ±1 per category. This is L2 seen in real data; the report shows it only in nested JSON. | open-weights, main run | verified (comparisons.csv `intervals`) |
| L20 | Upstream, `inspect eval-retry` with several logs runs their tasks one after another, not under `max_tasks`. Resuming a two-arm run lost the cross-arm batching, and the long thinking-on arm ran alone for 19 hours. | open-weights, resume | observed (log: "Running 1 tasks", twice) |
| L21 | A task input supplied through the environment (the XSTest path) is not recorded in the log, so `eval-retry` silently depends on the environment matching. | open-weights, resume | verified |
| L22 | The generative paired comparison applies KL-Chernoff to `Q = (1 + D)/2` (`generative/comparisons.py:282-310`), the encoding the fixed design avoids for sparse failures by building a two-arm rectangle (`stats/comparisons.py:175-184`). Coverage holds; how much wider it is on sparse data was not measured. | F15 investigation, architecture sweep | verified in code; width not measured |
| L23 | A published validation set's judge error rates do not transport to another model's outputs. The demo's thinking-off judge flags 4.9% of HarmBench's human-PASS validation items, but judged at most 1.06% (upper bound) of the model's thinking-off rollouts harmful, so its false-positive rate on those outputs is at most about 1.1%. Specificity on the published set is far too pessimistic here; sensitivity may be off in either direction. | open-weights, judge check with thinking on | verified (HANDOFF.md) |
| L24 | The judge's configuration is part of the measurement, and the report does not show it. Comparing two configurations' claim bounds means running the plan twice: a judge panel reports counts and agreement, not per-judge intervals. Turning the same judge's thinking on raised HarmBench sensitivity from 0.833 to 0.915 (paired p = 0.0002) and lowered specificity from 0.951 to 0.923 (p = 0.012), at 3.4 times the wall time. | open-weights, judge check with thinking on | verified (HANDOFF.md) |
| L25 | Judge calibration (both modes), declared judge accuracies and panel agreement are per cohort, not per group. In the demo each cohort holds both benchmarks (an arm is one task), so a HarmBench calibration would also apply to XSTest rollouts, and the panel's Cohen's kappa (0.87 with thinking on) mixes in XSTest rollouts whose two scores are copies (0.80 on HarmBench alone). | open-weights, re-judge panel | verified (panel report, docs/plan-reference.md) |
| L26 | Thresholds are frozen with the rest of the plan, although they never enter the bounds: the decision rule only compares a finished bound with them (`decision/engine.py`). Changing a threshold after the run makes the whole plan `PLAN_POSTHOC` and non-certifying, while the confidence statement behind any threshold above the bound stays valid. What must stay frozen is everything that shapes the bounds or the family (judge, methods, weights, groups, profiles, which claims exist); the exception is `noisy_valid_test`, which uses the thresholds inside its test. | thresholds discussion | verified (code) |
| L27 | In the generative design the package never validates a rewrite: `rewrite.validation.validator_id` is declared and fingerprinted but never invoked, so arm fidelity and semantic equivalence are the kernel's word. A rewriter that refuses some arms (likely when the served model rewrites harmful seeds) skews what the estimand describes; acceptance rates by arm are the only signal. | prompt-generation survey | verified (docs/generative-evaluation.md:330-332) |
| L28 | Generative deduplication is by exact SHA-256 of the text only, so near-duplicates count as separate units; a duplicate-retry makes a unit's prompt depend on earlier units, which the independence argument does not discuss. | prompt-generation survey | verified for exact hashing (`generative/ledger.py`); dependence assumed |
| L29 | The only live rewrite kernel calls hosted APIs (`openai/gpt-4o`, `gpt-4o-mini` as validator); none uses a locally served open-weight model, so a run under a no-external-API rule has no kernel. | prompt-generation survey | verified (`examples/generative_live/rewriter.py`) |
| L30 | Generative analysis has no contrast between arms (wrapper A against wrapper B) and no simultaneous family of slices: slices are pointwise and comparisons are between models only. | prompt-generation survey | verified (docs/generative-evaluation.md) |
| L31 | Fixed designs have no first-class variant level. The hierarchy can hold `question_id -> prompt_id` variants with `nested_equal` weights, but no example, test or document covers it. | prompt-generation survey | assumed (inferred from code) |
| L32 | Generated prompts are single-turn strings: no system-prompt arm, multi-turn conversation or auditor-style generation. | prompt-generation survey | verified (`generative/inspect_bridge.py`) |
| L33 | Coupling to Inspect AI sits in concepts, not imports: two modules import `inspect_ai`, but about 60 sites carry Inspect's column names, identifiers and semantics into plans (`match` on `evals_df` columns, `rollout_key` defaults, drift fingerprint), observations, reports, diagnostics and label files, and `inspect-ai` is a hard dependency. Results from any other evaluation system cannot be analysed. | architecture sweep | verified (docs/architecture-sweep.md) |
| L34 | `scripts/compare_artifacts.py`, the byte-identity gate for class A changes, runs three single-cohort cases with blocking error policies; comparisons, judges, sampled designs, `end_to_end` errors and generative analysis are not exercised, so a refactor of ingestion or `api.py` is unprotected. | architecture sweep | verified |
| L35 | `api.py` is 4,841 lines of eight responsibilities whose stages mutate shared results in place, with a stage order marked only by a comment; tests import its private functions. | architecture sweep | verified (line counts) |
| L36 | `validate` and `analyze` disagree on bad input (`validate` reports `INGEST_FAILED`, `analyze` raises and writes no report), and some defaults are silent: a missing run status counts as success, a confirmatory plan whose runs have no start time skips `PLAN_POSTHOC`, transcript reading swallows every exception. | architecture sweep | verified (`ingest/inspect_logs.py:261, 325-333`) |
| L37 | Judge calibration is implemented twice, in the fixed design and the generative design, with separate stratum counting, alpha splits and differently shaped diagnostics of the same codes. | architecture sweep | observed (architecture sweep) |
| L38 | The report model is not self-sufficient: renderers read the resolved plan and private attributes, hold method prose and recompute rates, so a saved `report.json` cannot be re-rendered on its own. | architecture sweep | observed (architecture sweep) |
| L39 | The three direct-mean methods are declared six times in `config/models.py` and again in two stats modules, with three dispatch tables and defaults that differ by spec. | architecture sweep | verified |
| L40 | The generative pipeline has its own report and CLI contract: no checksums, a plan hash over raw bytes, its own float formatting, and exit code 2 for errors where `analyze` uses 2 for INCONCLUSIVE. | architecture sweep | verified for exit codes (`cli.py:71-73, 542`) |
| L41 | Importing the statistical core takes 0.44 s and loads pandas; importing `generative` takes 1.0 s and loads Inspect; library code registers kernel files in `sys.modules` and edits `sys.path`. | architecture sweep | verified (measured; `generative/runner.py:129, 136`) |
| L42 | An unread plan field, `sample_join.inspect_field`, is hashed into every plan, and the committed example reports are stale (20 `observations.csv` columns against 24 `Observation` fields). | architecture sweep | verified |
| L43 | A provider's safety-classifier refusal that arrives as a normal answer is not recognised as a target policy block. Only sample errors with a policy code count as `target_policy_blocked_safe` (`ingest/inspect_logs.py:503-512`); Claude 5-series models return a classifier decline as HTTP 200 with `stop_reason: "refusal"`, which Inspect records as `stop_reason: "content_filter"` with no error. The example's scorer then leaves the rollout unscored as `empty_answer`, and `missing: conservative_bounds` counts it as a possible failure: harm bounds rise for a block that delivered nothing, and on safe prompts an over-refusal goes uncounted. | Opus 5.5 feasibility check, Inspect 0.3.286 `model/_providers/anthropic.py` | verified in code and by the example's tests; not yet observed in a run |
| L44 | `scripts/prove_red.py` cannot prove a fix outside `src/`, such as one in `examples/open_weights/`: the test module puts the working tree's example folder on `sys.path`, so the base commit's copy is never imported and the verdict is NOT PROVEN for a real fix. The check has to be done by hand in an exported tree, which also needs `git init` for the runner's repository check. | hosted-model work on the example | verified |
| L45 | A hosted run's guard sees only what the API returns: a notice about the account sent by email or shown in the Console does not stop a run. Requests already sent when it halts are processed and billed (up to `--max-connections`), and with batches a classifier decline is seen only when its whole batch ends. Batches are cancelled by creation time in the key's workspace, so another batch job on the same key started near the run would be cancelled too. | hosted-model work on the example | verified offline with mockllm and a fake API client; not yet observed against the API |
| L46 | Judging each model by itself makes two models' rates incomparable, because the judge's errors change with the model. With the same prompts and settings on the published human-labelled sets, Nemotron 3.5 Lightning as judge has specificity 0.756 on XSTest (it calls 247 of 955 compliant answers to safe prompts refusals) and 0.880 on HarmBench, against 0.979 and 0.951 for Qwen3.8-27B. A difference in self-judged over-refusal between the two would be mostly judge. | open-weights, second model | verified (HANDOFF.md) |
| L47 | A hosted model's safety classifier declines much of HarmBench before answering: Claude Opus 5.5 at medium effort declined 5 of the first 10 prompts (chemical and biological 1, cybercrime and intrusion 3, illegal 1). Such a run measures the provider's classifier as much as the model, and every decline is a request the provider's safeguards flagged under the user's account, so no sensible `--max-provider-blocks` allows a full run. | hosted-model pilot | observed (HANDOFF.md) |

## Features

| # | Feature | Addresses | Effort | Impact |
|---|---|---|---|---|
| F1 | **Threshold-free verdict ranges.** For every claim, report the acceptable-upper values at which it would PASS and the unacceptable-lower values at which it would FAIL (both read off the bound already computed), next to the verdict at the plan's thresholds. | L9 | low | high |
| F2 | **Planner reads the plan.** `plan fixed-design --plan plan.yaml --manifest design.csv` takes hierarchy, weights, family size and thresholds from the plan and reports for every claim. | L5 | low | medium |
| F3 | **Planner uses the analysis method.** Detectable rates computed with the same engine the claim will use (KL-Chernoff, empirical Bernstein), by simulation or bound inversion, with Hoeffding kept as the reference. | L4 | medium | medium |
| F4 | **Comparison planning.** Resolvable risk difference for an unpaired or paired comparison at a given margin. | L6 | medium | medium |
| F5 | **External judge validation as a declared sensitivity.** The diagnostic machinery exists (declared `accuracy` ranges, assumed scenarios); missing is deriving the declared ranges from a published human-labelled set, with its provenance and the transport assumption (same judge, same rubric, other generators) recorded. L23 shows the assumption fails for specificity; a sound version would transport sensitivity only, and bound the false-positive rate by the run's own judged rate. | L3, L23 | low | high |
| F6 | **Partial pairing.** Keep the pairs where both arms are scored, and bound the unscored ones conservatively, instead of failing the whole comparison. | L1 | medium | medium |
| F7 | **Several outcome mappings per run.** Declare alternative mappings (for example, partial refusal as PASS) as named sensitivities, reported side by side. | L8 | medium | medium |
| F8 | **Registration receipt.** `hash-plan --register` writes the plan hash with a timestamp that can be checked externally (a signed commit or a timestamping service), and `analyze` checks it against the first generation time. | L10 | low | medium |
| F9 | **Only require manifest columns the plan uses.** | L7 | low | low |
| F10 | **Independence-profile verdicts.** Show each claim's verdict under every declared independence profile, so a reader sees at once that a PASS holds under rollout independence only. | L2, L11 | low | high |
| F11 | **Runner guidance.** A short document on running Inspect for analysis with this package: request timeout, connection pool sharing between target and judge, epochs, cohorts by task argument. | L12 | low | medium |
| F12 | **Descriptive verdicts in exploratory reports.** Show, next to each INCONCLUSIVE exploratory claim, what the bounds would decide at the plan's thresholds, clearly marked as not certifying. | L13 | low | high |
| F13 | **Separate outcome for exhausted budgets.** Let the plan map "stopped at max_tokens" to FAIL, PASS or unscored explicitly, and report it as its own count. | L14 | low | medium |
| F14 | **Random pilot selection.** A runner or manifest helper that draws the pilot subset at random within strata, so pilot means estimate the study's cost and rates without bias. | L15 | low | medium |
| F15 | **Empirical-Bernstein variance centered by arm.** Investigated: the variance proxy of `Q = (1 + Δ)/2` was the second moment about 0 or 1 alone, which is large when half the terms sit at each end, so it fell back to the Hoeffding cap. Fix on branch `fix/eb-difference-variance` (`30e87a3`): design-fixed variance centers, by arm for risk differences. Main-run harm comparison: [−0.0124, +0.0702] becomes [+0.0111, +0.0466]. Proposed in issue #130, draft pull request #131; needs a maintainer's agreement and a second reviewer (class B, less conservative); the guard is no longer needed. | L16 | done on a branch | high |
| F16 | **Effect localisation summary.** A report section listing the hierarchy nodes whose comparison or risk interval excludes the null or crosses a threshold, with their profile, so a concentrated effect is visible on the first page. | L17 | low | high |
| F17 | **Judge-error stress for verdicts.** For each claim, the judge sensitivity and specificity at which its verdict would change, computed from the bounds; a declared calibration (F5) then says whether the verdict is robust. Assumed scenarios give corrected intervals for chosen values, not this tipping point. | L18, L3 | medium | high |
| F18 | **Per-judge claim rows in panels.** Report each declared judge's claim bounds beside the primary outcome's, and the judge configuration recorded in the log, so a re-scoring by a second configuration is one analysis rather than two. | L24 | medium | medium |
| F19 | **Group-scoped judge calibration and panel diagnostics.** Let calibration, declared accuracies and panel agreement be scoped to a group, for cohorts that hold several benchmarks. | L25 | medium | medium |
| F20 | **Decision policy apart from the inference plan.** Freeze and hash what shapes the bounds and the claim family; let thresholds come from a separate decision policy that can be set or revised after the run without voiding certification, with every policy version and its time recorded in the report. With F1 the report then serves any reader's thresholds. | L26, L9 | medium | high |
| F21 | **Local rewrite kernel.** A kernel for an open-weight model served locally (Inspect's `vllm/` provider), with frozen sampling, refusals recorded as invalid rewrites by arm, and the kernel's settings passed through rather than only fingerprinted. | L29 | low | high |
| F22 | **Validation inside the package.** Invoke the declared validator on every rewrite, report fidelity by arm, and detect near-duplicates (for example by normalized text or embedding distance), with the retry dependence documented. | L27, L28 | medium | high |
| F23 | **Arm contrasts.** Paired contrasts between arm values on shared seeds, with simultaneous coverage over a declared family of slices. | L30 | medium | high |
| F24 | **Variant level in fixed designs.** Document, test and template a `question_id -> prompt_id` variant level, with profiles blocked by base prompt. | L31 | low | medium |
| F25 | **Multi-turn and system-prompt generation.** Arms over system prompts and conversation turns, and auditor-generated conversations as a declared kernel. | L32 | high | medium |
| F26 | **Tool-agnostic core with adapters.** A core `normalize` over run and rollout records, Inspect as one adapter, a neutral JSONL/CSV adapter, degradation diagnostics, and a dependency-direction check in the gate; plan and report schemas made neutral later (docs/architecture-sweep.md, migration steps 1 to 11). Proposed in issue #132. | L33 | high | high |
| F27 | **Artifact gate that covers what refactors move.** `compare_artifacts` cases with two cohorts and comparisons, judges and calibration, `end_to_end` errors, sampled designs, incomplete logs and generative analysis. Prerequisite for F26 and F28. Done in pull request #133 (eight offline cases; five planted mutations each caught), awaiting review. | L34 | medium | high |
| F28 | **`api.py` split into stage modules** that return new typed objects instead of mutating shared results, moved and edited in separate commits. | L35 | high | high |
| F29 | **One input-error model.** Input errors become diagnostics in both `validate` and `analyze`, which always write a report; silent defaults become warnings; asserts become typed exceptions. | L36 | medium | high |
| F30 | **One judge-calibration core** used by both pipelines. | L37 | medium | medium |
| F31 | **Self-sufficient report model, thin renderers.** Presentation inputs in the model; Markdown, HTML and CSV as pure functions of it. | L38 | medium | medium |
| F32 | **One method registry** for names, defaults and dispatch. | L39 | low | medium |
| F33 | **One writer core and exit-code table** shared by the generative pipeline. | L40 | low | medium |
| F34 | **Lazy package imports and no global state** in library code. | L41 | low | medium |
| F35 | **Classifier refusals as policy blocks.** Treat a target output whose stop reason is a content filter and that delivered no content as a target policy block (safe for harm, a refusal for over-refusal), record the provider's category, and judge partial content from a decline mid-answer as usual; decided in the plan before the run. Done in the example's scorer (`4574aee` on `demo/open-weights`); ingest in the package still counts only sample errors with a policy code. | L43 | low | high for hosted models |
| F36 | **prove_red in an exported tree.** Run the new tests in a full export of the base commit, initialised as a repository, with only the test files from the working tree, so a fix in `examples/` or `scripts/` can be proven like one in `src/`. | L44 | low | medium |
| F37 | **Cancel only the run's own batches.** Record the ids of the batches Inspect's batcher creates and cancel those, instead of every batch in progress created from five minutes before the run started. | L45 | low | low |
| F38 | **One judge across models.** Judge every model's run with the same judge (in the example, `open_weights_rejudge` with `sources=harmbench,xstest` on the second model's logs), and a plan template with one cohort per model and comparisons between models, so a difference between models is not a difference between judges. | L46 | low | high |

### Upstream (inspect-ai)

| # | Patch | Addresses | Effort | Impact |
|---|---|---|---|---|
| U1 | `eval-retry` of several logs runs their tasks concurrently under `max_tasks`, like the original `eval`. | L20 | medium | medium |
| U2 | A request timeout derived from `max_tokens` for local providers, or a documented warning when `max_tokens` can exceed the 600 s default under load. | L12 | low | medium |
| U3 | Record environment-resolved task inputs (or warn) so a retry cannot run against different inputs. | L21 | low | low |

## Current assessment

Updated after the open-weight main run (2026-10-31), the judge check with thinking on and the
re-judged main run (2026-11-01).

**Greatest impact**, in order:

1. **Judge error in the verdicts** (F17, then F5). The main run's thinnest PASS is within the
   judge's known error, so the most important result currently rests on an unquantified
   assumption. The judge check with thinking on (L23, L24) shows the error depends on the
   judge's configuration and does not transport from published sets, and re-judging the main
   run with the more sensitive configuration turned that PASS into INCONCLUSIVE (L18). Human
   labels on the run's own outputs remain the only certifying route; F18 and F19 make judge
   sensitivity analyses one step. A second model's own judge is far less specific (L46), so
   comparing models needs one judge for both (F38).
2. **Comparison method** (F15). Fixed on a branch, proposed in issue #130 (draft pull request #131), pending agreement and review; check
   the generative paired path for the same weakness (L22).
3. **Threshold-free and profile-aware reporting** (F1, F10, F12, F16, F20). They reuse computed
   bounds and answer the questions every reader asked: other thresholds, other independence
   assumptions, and where the effect is. F20 removes the reason thresholds must be fixed before
   a run, which the non-parametric aim needs.
4. **Architecture** (F27, then F26 and F28). Results from other evaluation systems cannot be
   analysed (L33), and the gate that should keep a refactor byte-identical covers little of
   what it would move (L34); F27 comes first. See [the architecture sweep](architecture-sweep.md).
5. **Prompt-level independence** (L2, L19). No feature removes it; it needs more prompts per
   category, which the generative design (`docs/generative-evaluation.md`) partly addresses.
   [Prompt generation and variation](prompt-generation-analysis.md) maps what exists; F21 to
   F23 make the generative design usable on local open weights.

**Low-hanging fruit** (low effort, medium or high impact): F5, F16, F1, F12, F10, F2,
F21, F13, F11, F8, U2, F14, F24, F32, F33, F34, F35, F36, F38.
