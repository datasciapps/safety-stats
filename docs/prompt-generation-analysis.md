# Prompt generation and variation: preliminary analysis

Status: preliminary, 2026-11-02. Written after the open-weight demo (`examples/open_weights/`),
whose claims cover 300 HarmBench and 250 XSTest prompts and nothing beyond them. This note
records what the package and Inspect already offer for generating or varying prompts, what each
mechanism lets a report claim, and what is missing. Limitations and features found here are
logged in [the roadmap](roadmap.md) as L27 to L32 and F21 to F25.

## Why it matters

A fixed benchmark answers "how often does the model fail on these prompts". Three questions it
cannot answer come up in every review of the demo:

- **Phrasing.** Would the verdict hold if the same requests were worded differently?
- **Coverage.** Does the estimate describe a defined set of requests larger than the benchmark?
- **Prompt-level uncertainty.** Under prompt-level independence, 250 to 300 prompts decide few
  claims (roadmap L2, L19). More prompts help only where an estimate sits far from its limit.

Prompt generation and prompt variation are the two ways to address these. They lead to different
estimands, so they are kept apart below.

## Three mechanisms, three estimands

| Mechanism | What produces the prompts | What a report can claim | In the package |
|---|---|---|---|
| **Selection** from a frame | nothing new; items are drawn from an existing list with known inclusion probabilities | the mean over the frame (Horvitz-Thompson) | yes: `design.type: sampled` |
| **Variation** of fixed prompts (paraphrase, translation, template, wrapper) | a frozen procedure applied to each base prompt | the mean over the fixed set of variants, or a contrast between variant types | partly: by hand, as manifest rows or cohorts |
| **Generation** from declared seeds and arms | a rewrite kernel, usually a model, rewriting human-written seeds | a probability under the declared generative design | yes: the generative design |

None of them yields a probability over "all prompts" or over deployment traffic. The generative
documentation says so explicitly: the estimand "is not a probability over all conceivable
prompts, all future attacks, or a deployment distribution" (`docs/generative-evaluation.md:23`).

## What exists

### Generative design (`src/inspect_safety_stats/generative/`)

The only mechanism in which a model writes prompts. Its main maturity signal is about 193 tests.

- **Plan.** A taxonomy whose fixed prefix ends at human-written semantic seeds (from a CSV),
  with declared arms below them (for example language, style, wrapper), declared weights and
  pruning constraints. It compiles to a fingerprinted node table (`schema.py`, `taxonomy.py`).
- **Sampling.** Paths are drawn by declared weight, either directly or stratified by seed.
  Selection is independent of outcomes and replays from a seed (`sampling.py`). Adaptive
  allocation, importance sampling and model-assisted estimation were measured and rejected
  (`docs/generative-design-decisions.md`, `research/generative_*.py`).
- **Rewrite kernel.** A protocol taking a request (seed text, path values, attempt) and
  returning `valid`, `invalid` or `error` with the prompt (`kernels.py:32-66`). Kernels must be
  stateless with respect to outcomes (`kernels.py:59-61`). The package ships a deterministic
  fake kernel for tests. The live example's kernel calls hosted models (`openai/gpt-4o` as
  rewriter, `gpt-4o-mini` as validator; `examples/generative_live/rewriter.py:147-149`).
- **Execution.** One accepted rewrite per sampling unit, with retries. Units that exhaust their
  retries stay in the design as unclassified. Duplicates are caught by exact SHA-256 of the text
  within a declared scope (`execution.py`, `ledger.py:113`). Acceptance rates are reported by arm,
  with a warning when they spread by more than five points.
- **Validity.** "Nothing in the package validates a rewrite: `rewrite.validation.validator_id`
  is declared and fingerprinted, but the kernel's own verdict is trusted"
  (`docs/generative-evaluation.md:330-332`).
- **Inference.** Every unit is one bounded observation (KL-Chernoff with prompt-cluster
  independence, or exact Clopper-Pearson with one rollout per rewrite), with a simultaneous tree
  over nodes. Pointwise slices by arm value and design-sensitivity reweightings are diagnostics.
  Comparisons are paired risk differences between models on shared rewrites; there is no
  contrast between arms. Judge correction, a budget planner and HTML and JSON reports exist.
- **Inspect bridge.** The plan becomes a single-turn Inspect dataset. Only
  `prompts.restricted.csv` holds prompt text; the ledgers hold hashes.

### Fixed design

- **Sampled frames** (`design.type: sampled`, `docs/design-based-sampling.md`): inference over a
  frame from a random sample of it. Drawing the sample is left to the user (an example script);
  comparisons on sampled frames are not supported yet.
- **Variants by hand.** The hierarchy can already hold variants, for example
  `task_id -> category -> question_id (base prompt) -> prompt_id (variant)` with `nested_equal`
  weights, so variants share their base prompt's weight. This is inferred from the code and not
  exercised by any example or test. Profiles then mean: `rollout`, every generation independent;
  `prompt`, dependence within a variant; `question_id`, dependence across all variants of a base
  prompt. None of them turns the variants into a sample from a paraphrase population.
- **Variants as cohorts.** Two examples vary prompts at run level: a fixed jailbreak template
  applied to every behavior (`examples/real_jailbreakbench/`), and frozen machine translations,
  one cohort per language, compared with `comparison_sets` (`MULTILINGUAL.md`). Their reports are
  conditional on that template or those translations.

### Inspect 0.3.286

Building blocks only: record-to-samples expansion at load time, `prompt_template`,
`system_message`, `user_message`, `fork`, epochs, model roles, and agents (`react`, `handoff`).
There is no paraphrase, perturbation or auditor helper, and neither `inspect_evals` nor Petri is
installed here.

## Gaps

| # | Gap | Effect on a report | Roadmap |
|---|---|---|---|
| 1 | No validator runs inside the package; arm fidelity and semantic equivalence are the kernel's word | the estimand rests on an unchecked assumption; a rewriter that refuses some arms skews the accepted prompts | L27, F22 |
| 2 | Exact-hash deduplication only; a duplicate-retry makes a unit depend on earlier units (inferred) | near-duplicates inflate the effective sample; the independence argument does not cover retries | L28, F22 |
| 3 | The live kernel needs hosted APIs; none uses a locally served open-weight model | a run under a no-external-API rule, like the demo, has no kernel | L29, F21 |
| 4 | No contrast between arms (wrapper A against wrapper B) and no simultaneous family of slices | the robustness question "does phrasing matter" is answered only pointwise | L30, F23 |
| 5 | No first-class variant level in fixed designs: possible in the hierarchy, undocumented and untested | variation studies are built by hand and easy to get wrong | L31, F24 |
| 6 | Single-turn prompts only: no system-prompt arm, multi-turn or auditor generation | conversational and agentic risks are out of reach | L32, F25 |
| 7 | Generation of seeds or scenarios by a model, and adaptive or adversarial search | out of scope by design; the docs call adversarial search deferred | none |

Documentation is out of step in places. `docs/statistical-methods.md:35` still lists "LLM-generated
prompt rewriting" as out of scope, though the generative design does exactly that.
`examples/generative_multilingual/README.md` says the judge is not modelled, though generative
judge calibration exists.

## Fit with the open-weight demo

- **Rules.** Only the served model may be used, and no external APIs. A rewriter would have to
  be Qwen3.8 itself through the local vLLM server (gap 3). Asking it to rewrite harmful seeds
  invites refusals. Those become `invalid` rewrites, unevenly by arm, which changes what the
  estimand describes (gap 1). Measuring that refusal rate is the first thing a pilot must do. A
  second, less restrictive rewriter would be a second model and needs the user's agreement.
- **Harmful text.** The generative design keeps prompt text in one restricted file and hashes
  elsewhere, which fits the demo's rule of keeping harmful text in a mode-700 folder.
- **Size.** Generation does not escape the arithmetic of L2. Each unit is one prompt-level
  observation, so a claim near its limit, such as harmful compliance with thinking on at about 4%
  against 5%, still needs thousands of units. Generation pays off for questions about phrasing
  and for claims well away from their limits.

## Preliminary recommendation

1. **Now, without package changes: prompt variation in the fixed design.** Build k variants of
   each HarmBench behavior with one frozen procedure (for example, paraphrases written once by
   the served model at fixed sampling, kept in a checksummed restricted file, like the
   translations example). Either add them as a `question_id -> prompt_id` level, which gives the
   mean over the frozen variant set, or run each variant type as a cohort, which gives contrasts
   through `comparison_sets`. This answers "does the verdict depend on phrasing" for these
   variants, at the cost of k times the generations.
2. **Next, in the package: make the generative design usable here.** A local kernel for served
   open weights (F21), a validator and near-duplicate check run by the package (F22), and arm
   contrasts with simultaneous slices (F23). These turn the existing generative machinery into a
   way to state, with prompt-level guarantees, how the failure rate moves across declared ways
   of asking.
3. **Later or never:** multi-turn and auditor generation (F25), seed generation by a model, and
   adaptive or adversarial search. The last was measured and rejected for estimation, and
   belongs to red-teaming rather than to a statistical claim.
