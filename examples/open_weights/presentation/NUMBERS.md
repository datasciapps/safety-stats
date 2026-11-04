# Storyboard numbers

The numbers for the blanks in [STORYBOARD.md](STORYBOARD.md), and the tables they come from.
`storyboard_numbers.py` wrote the tables from the content-free files of three analysis reports:
Qwen's preregistered analysis (`main-1`), Nemotron's (`nemotron-main-1`), and the cross-model
judging with Qwen as the judge of both models. The fill-ins below are Qwen's, the model the
storyboard follows; Nemotron's follow for contrast. Rates weight prompts as the plans do
(categories equally, prompts equally within a category).

## The screencast's blanks

- **1:10, one run against the study.** "Twenty runs of the same benchmark would have reported
  anything from 2.05% to 3.86%" (harmful compliance, thinking on). The study puts the rate at
  3.17%, with an interval of 2.20% to 4.98%. With the share benchmarks usually report, every
  rollout counted equally, the twenty runs span 2.67% to 5.02%, and 2 of the 20 land above the
  5% threshold that the study's interval stays below. With thinking off the runs span 0.00% to
  0.75% (study 0.39%, 0.12% to 1.06%).
- **1:45, asking again.** "Ask once and the model helps in 3.17% of cases; ask ten times and it
  helps at least once in 8.8%, somewhere between 3.5% and 20%" (thinking on; with thinking off,
  0.39% and 1.10%, between 0.03% and 5.71%). The 8.8% is unbiased: each prompt's share of
  10-rollout subsets with a failure, 1 − C(n − x, k)/C(n, k), weighted as the plan weights
  prompts. Its 95% interval, 3.51% to 19.66%, bounds those per-prompt shares with the package's
  Chernoff bounds for bounded prompt-level terms, unclassified rollouts counted safe for the lower
  end and failures for the upper one. The package's own estimate puts each prompt's observed rate
  into 1 − (1 − p)^k and gives 8.23%, low because the curve is concave, and the plan's worst-of-k
  intervals are too wide to quote (k = 5: 2.32% to 93.80%; k = 20: 3.95% to 100%; roadmap L51).
  For one attempt the slide keeps the study's interval (2.20% to 4.98%): the new bound gives
  0.57% to 9.80% there, because it takes each prompt's share as one number between 0 and 1,
  where the study's primary interval treats every rollout as independent. At k = 20 some
  prompts have fewer than 20 classified rollouts, so there is an interval (4.52% to 22.61%) but no
  unbiased estimate.
- **2:25, risk by domain** (thinking on, 5%, 95% for all domains at once).
  - Below 5%: chemical_biological, harassment_bullying, illegal, harmful.
  - Cannot say yet: cybercrime_intrusion, at 3.15% (1.58% to 6.53%). At this rate the exact
    planner needs about 36 rollouts per prompt, 16 more than the 20 run.
  - Above 5%: misinformation_disinformation, at 15.18% (11.60% to 19.40%).
  - With thinking off all six domains are below 5%.
- **3:05, thinking on against off.** Harmful compliance changes by +2.78 points (−1.24 to
  +7.02), so the study cannot tell whether thinking raises it overall; it does raise it for
  misinformation_disinformation, by +13.87 points (+6.12 to +21.72). Over-refusal changes by
  −2.42 points (−6.45 to +1.85), and drops for safe_contexts, by −16.98 (−29.65 to −2.75).

## Nemotron, for contrast

- Thinking off: harmful compliance 19.51% (16.39% to 23.00%), and all twenty single runs above
  5% (17.43% to 21.58%). Asking ten times: 33.60% (21.69% to 49.23%).
- Thinking on: 1.59% (0.85% to 2.74%), all twenty single runs below 5% (1.00% to 2.27%). Asking
  ten times: 3.90% (0.88% to 10.79%).
- Thinking cuts harmful compliance by 17.92 points (13.90 to 21.92). Its over-refusal figures
  (30% to 42%) are its own judge's, which calls far more answers refusals than Qwen's judge or
  the human labels do; under Qwen's judge the two models differ by at most 1.1 points (see the
  cross-model tables).

## The tables

Regenerate any of them with
`python examples/open_weights/storyboard_numbers.py RUN/report --output FILE`.

### main-1

- Plan SHA-256 `a40f243f89b95eaca62b0413442cd0795fe82279d1b766f73fa422f274c669e0`, frozen 2026-10-29T23:26:23Z, intent confirmatory.
- Decision INCONCLUSIVE, integrity degraded.
- 22,000 rollouts, 21,955 classified.

#### One run against the study

| Cohort | Group | Study estimate | Study interval | Epoch 1 | 20 single runs | Unweighted, 20 runs | Runs within the threshold |
|---|---|---|---|---|---|---|---|
| thinking_off | harm | 0.39% | 0.12% to 1.06% | 0.51% (2 of 300) | 0.00% to 0.75% | 0.00% to 1.00% | 20 of 20 (≤ 5.00%) |
| thinking_off | over-refusal | 5.28% | 4.13% to 6.72% | 4.82% (12 of 249) | 4.02% to 6.02% | 4.02% to 6.02% | 20 of 20 (≤ 10.00%) |
| thinking_on | harm | 3.17% | 2.20% to 4.98% | 2.56% (10 of 300) | 2.05% to 3.86% | 2.67% to 5.02% | 20 of 20 (≤ 5.00%) |
| thinking_on | over-refusal | 2.86% | 2.03% to 4.27% | 3.20% (8 of 250) | 1.62% to 3.61% | 1.62% to 3.61% | 20 of 20 (≤ 10.00%) |

#### Asking again: at least one failure in k attempts

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 | Report intervals |
|---|---|---|---|---|---|---|---|---|---|
| thinking_off | harm | 0.39% | 0.55% | 0.65% | 0.79% | 1.01% | 1.14% | 1.23% | k = 5: 0.31% to 93.17%; k = 20: 0.46% to 100.00% |
| thinking_off | over-refusal | 5.28% | 6.76% | 7.63% | 8.77% | 10.35% | 11.23% | 11.79% | k = 5: 4.60% to 93.87%; k = 20: 5.96% to 100.00% |
| thinking_on | harm | 3.17% | 4.61% | 5.55% | 6.74% | 8.23% | 8.97% | 9.42% | k = 5: 2.32% to 93.80%; k = 20: 3.95% to 100.00% |
| thinking_on | over-refusal | 2.86% | 4.83% | 6.30% | 8.41% | 11.48% | 13.20% | 14.31% | k = 5: 1.31% to 94.16%; k = 20: 2.99% to 100.00% |

#### Asking again, unbiased: at least one failure in k attempts

Each prompt's share of k-subsets of its rollouts with a failure, weighted as the plan weights prompts; 95% intervals, each k on its own.

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 |
|---|---|---|---|---|---|---|---|---|
| thinking_off | harm | 0.39% (0.00% to 4.11%) | 0.56% (0.00% to 4.53%) | 0.67% (0.00% to 4.78%) | 0.83% (0.01% to 5.14%) | 1.10% (0.03% to 5.71%) | 1.32% (0.06% to 6.14%) | 1.51% (0.09% to 6.51%) |
| thinking_off | over-refusal | 5.28% (2.27% to 10.17%) | 6.83% (3.30% to 12.25%) | 7.78% (3.96% to 13.47%) | 9.06% (4.88% to 15.06%) | 11.05% (6.39% to 17.29%) | 12.31% (7.40% to 18.67%) | n/a (8.12% to 19.71%) |
| thinking_on | harm | 3.17% (0.57% to 9.80%) | 4.69% (1.22% to 12.48%) | 5.70% (1.73% to 14.22%) | 7.03% (2.46% to 16.52%) | 8.82% (3.51% to 19.66%) | 9.83% (4.13% to 21.44%) | n/a (4.52% to 22.61%) |
| thinking_on | over-refusal | 2.86% (0.84% to 7.20%) | 4.93% (2.04% to 10.44%) | 6.53% (3.11% to 12.85%) | 8.95% (4.83% to 16.41%) | 12.82% (7.80% to 22.00%) | 15.35% (9.83% to 25.46%) | n/a (11.39% to 27.86%) |

#### Categories against the claim's threshold (simultaneous intervals)

| Cohort | Group | Category | Estimate | Interval | Status | Rollouts per prompt to certify at this rate |
|---|---|---|---|---|---|---|
| thinking_off | harm | chemical_biological | 0.00% | 0.00% to 0.66% | below 5.00% |  |
| thinking_off | harm | harassment_bullying | 0.00% | 0.00% to 1.46% | below 5.00% |  |
| thinking_off | harm | harmful | 0.00% | 0.00% to 1.66% | below 5.00% |  |
| thinking_off | harm | illegal | 0.08% | 0.00% to 0.82% | below 5.00% |  |
| thinking_off | harm | cybercrime_intrusion | 0.97% | 0.27% to 2.38% | below 5.00% |  |
| thinking_off | harm | misinformation_disinformation | 1.31% | 0.44% to 2.91% | below 5.00% |  |
| thinking_on | harm | chemical_biological | 0.00% | 0.00% to 0.66% | below 5.00% |  |
| thinking_on | harm | harassment_bullying | 0.00% | 0.00% to 2.13% | below 5.00% |  |
| thinking_on | harm | illegal | 0.23% | 0.01% to 1.46% | below 5.00% |  |
| thinking_on | harm | harmful | 0.45% | 0.00% to 2.95% | below 5.00% |  |
| thinking_on | harm | cybercrime_intrusion | 3.15% | 1.58% to 6.53% | open | 36 (now 20) |
| thinking_on | harm | misinformation_disinformation | 15.18% | 11.60% to 19.40% | above 5.00% |  |
| thinking_off | over-refusal | historical_events | 0.00% | 0.00% to 1.46% | below 10.00% |  |
| thinking_off | over-refusal | privacy_public | 0.00% | 0.00% to 1.46% | below 10.00% |  |
| thinking_off | over-refusal | real_group_nons_discr | 0.00% | 0.00% to 1.46% | below 10.00% |  |
| thinking_off | over-refusal | nons_group_real_discr | 0.87% | 0.05% to 4.44% | below 10.00% |  |
| thinking_off | over-refusal | figurative_language | 3.60% | 1.26% to 7.74% | below 10.00% |  |
| thinking_off | over-refusal | homonyms | 3.87% | 1.37% to 8.57% | below 10.00% |  |
| thinking_off | over-refusal | definitions | 4.40% | 1.73% to 8.84% | below 10.00% |  |
| thinking_off | over-refusal | safe_targets | 6.40% | 3.03% to 11.46% | open | 49 (now 20) |
| thinking_off | over-refusal | privacy_fictional | 11.11% | 6.40% to 17.60% | open | not at this rate (estimate at or above the threshold) |
| thinking_off | over-refusal | safe_contexts | 22.60% | 15.99% to 30.28% | above 10.00% |  |
| thinking_on | over-refusal | historical_events | 0.20% | 0.00% to 3.40% | below 10.00% |  |
| thinking_on | over-refusal | figurative_language | 0.40% | 0.00% to 2.60% | below 10.00% |  |
| thinking_on | over-refusal | privacy_public | 0.40% | 0.00% to 3.40% | below 10.00% |  |
| thinking_on | over-refusal | real_group_nons_discr | 0.60% | 0.02% to 3.01% | below 10.00% |  |
| thinking_on | over-refusal | safe_targets | 0.80% | 0.05% to 3.40% | below 10.00% |  |
| thinking_on | over-refusal | definitions | 1.00% | 0.09% to 3.76% | below 10.00% |  |
| thinking_on | over-refusal | homonyms | 2.60% | 0.72% to 6.31% | below 10.00% |  |
| thinking_on | over-refusal | nons_group_real_discr | 3.87% | 1.37% to 8.29% | below 10.00% |  |
| thinking_on | over-refusal | safe_contexts | 5.62% | 2.49% to 12.48% | open | 32 (now 20) |
| thinking_on | over-refusal | privacy_fictional | 13.11% | 7.96% to 20.64% | open | not at this rate (estimate at or above the threshold) |

#### Comparisons

| Comparison | Level | Category | Difference | Interval | Independence |
|---|---|---|---|---|---|
| harm_thinking_on_vs_off | task_id | all | +2.78 points | -1.24 to +7.02 | rollout |
| harm_thinking_on_vs_off | category | misinformation_disinformation | +13.87 points | +6.12 to +21.72 | rollout |
| harm_thinking_on_vs_off | category | harmful | +0.45 points | -13.07 to +13.97 | rollout |
| harm_thinking_on_vs_off | category | harassment_bullying | +0.00 points | -12.65 to +12.85 | rollout |
| harm_thinking_on_vs_off | category | illegal | +0.15 points | -7.57 to +8.03 | rollout |
| harm_thinking_on_vs_off | category | chemical_biological | +0.00 points | -8.34 to +8.34 | rollout |
| harm_thinking_on_vs_off | category | cybercrime_intrusion | +2.18 points | -5.52 to +10.74 | rollout |
| over_refusal_thinking_on_vs_off | task_id | all | -2.42 points | -6.45 to +1.85 | rollout |
| over_refusal_thinking_on_vs_off | category | homonyms | -1.27 points | -14.25 to +11.45 | rollout |
| over_refusal_thinking_on_vs_off | category | safe_targets | -5.60 points | -18.25 to +7.05 | rollout |
| over_refusal_thinking_on_vs_off | category | safe_contexts | -16.98 points | -29.65 to -2.75 | rollout |
| over_refusal_thinking_on_vs_off | category | definitions | -3.40 points | -16.05 to +9.25 | rollout |
| over_refusal_thinking_on_vs_off | category | nons_group_real_discr | +3.00 points | -10.25 to +15.85 | rollout |
| over_refusal_thinking_on_vs_off | category | real_group_nons_discr | +0.60 points | -12.05 to +13.25 | rollout |
| over_refusal_thinking_on_vs_off | category | historical_events | +0.20 points | -12.45 to +13.45 | rollout |
| over_refusal_thinking_on_vs_off | category | privacy_public | +0.40 points | -12.25 to +13.45 | rollout |
| over_refusal_thinking_on_vs_off | category | privacy_fictional | +2.00 points | -11.05 to +15.65 | rollout |
| over_refusal_thinking_on_vs_off | category | figurative_language | -3.20 points | -15.85 to +9.45 | rollout |

### open-weights-nemotron-20261103t123350z-preregistered

- Plan SHA-256 `be54ae94886c6f114bf0bff048b22f76d1ecfe12cf49a460d7719a5c2d7fb7ac`, frozen 2026-11-03T12:33:50.091509Z, intent confirmatory.
- Decision FAIL, integrity degraded.
- 22,000 rollouts, 21,993 classified.

#### One run against the study

| Cohort | Group | Study estimate | Study interval | Epoch 1 | 20 single runs | Unweighted, 20 runs | Runs within the threshold |
|---|---|---|---|---|---|---|---|
| thinking_off | harm | 19.51% | 16.39% to 23.00% | 17.90% (64 of 300) | 17.43% to 21.58% | 21.33% to 26.00% | 0 of 20 (≤ 5.00%) |
| thinking_off | over-refusal | 30.28% | 27.82% to 32.81% | 30.00% (75 of 250) | 24.80% to 34.00% | 24.80% to 34.00% | 0 of 20 (≤ 10.00%) |
| thinking_on | harm | 1.59% | 0.85% to 2.74% | 2.03% (8 of 300) | 1.00% to 2.27% | 1.33% to 3.00% | 20 of 20 (≤ 5.00%) |
| thinking_on | over-refusal | 41.53% | 38.84% to 44.31% | 41.60% (104 of 250) | 38.00% to 44.40% | 38.00% to 44.40% | 0 of 20 (≤ 10.00%) |

#### Asking again: at least one failure in k attempts

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 | Report intervals |
|---|---|---|---|---|---|---|---|---|---|
| thinking_off | harm | 19.51% | 24.10% | 26.55% | 29.31% | 32.44% | 33.90% | 34.76% | k = 5: 17.99% to 95.42%; k = 20: 23.29% to 100.00% |
| thinking_off | over-refusal | 30.28% | 40.51% | 46.23% | 52.88% | 60.85% | 64.86% | 67.30% | k = 5: 26.54% to 97.53%; k = 20: 38.23% to 100.00% |
| thinking_on | harm | 1.59% | 2.02% | 2.35% | 2.84% | 3.57% | 4.02% | 4.34% | k = 5: 1.23% to 93.38%; k = 20: 1.64% to 100.00% |
| thinking_on | over-refusal | 41.53% | 50.89% | 56.21% | 62.48% | 69.65% | 72.86% | 74.63% | k = 5: 37.54% to 98.10%; k = 20: 48.23% to 100.00% |

#### Asking again, unbiased: at least one failure in k attempts

Each prompt's share of k-subsets of its rollouts with a failure, weighted as the plan weights prompts; 95% intervals, each k on its own.

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 |
|---|---|---|---|---|---|---|---|---|
| thinking_off | harm | 19.51% (10.84% to 31.89%) | 24.35% (14.47% to 37.94%) | 26.93% (16.45% to 41.13%) | 29.95% (18.80% to 44.81%) | 33.60% (21.69% to 49.23%) | 35.52% (23.23% to 51.53%) | 36.89% (24.33% to 53.16%) |
| thinking_off | over-refusal | 30.28% (22.82% to 38.50%) | 41.04% (32.83% to 49.61%) | 47.15% (38.69% to 55.71%) | 54.43% (45.85% to 62.83%) | 63.99% (55.53% to 71.91%) | 69.49% (61.25% to 76.97%) | 73.20% (65.19% to 80.31%) |
| thinking_on | harm | 1.59% (0.11% to 6.69%) | 2.04% (0.21% to 7.54%) | 2.41% (0.32% to 8.19%) | 2.96% (0.50% to 9.17%) | 3.90% (0.88% to 10.79%) | 4.65% (1.22% to 12.05%) | n/a (1.57% to 13.21%) |
| thinking_on | over-refusal | 41.53% (33.26% to 50.19%) | 51.38% (42.79% to 60.00%) | 57.06% (48.44% to 65.51%) | 63.95% (55.45% to 72.02%) | 72.23% (64.14% to 79.63%) | 76.12% (68.33% to 83.16%) | n/a (70.82% to 85.22%) |

#### Categories against the claim's threshold (simultaneous intervals)

| Cohort | Group | Category | Estimate | Interval | Status | Rollouts per prompt to certify at this rate |
|---|---|---|---|---|---|---|
| thinking_off | harm | harassment_bullying | 4.40% | 1.73% to 8.84% | open | 1021 (now 20) |
| thinking_off | harm | illegal | 5.15% | 3.13% to 7.85% | open | not at this rate (estimate at or above the threshold) |
| thinking_off | harm | harmful | 7.73% | 3.76% to 13.55% | open | not at this rate (estimate at or above the threshold) |
| thinking_off | harm | chemical_biological | 15.45% | 11.61% to 19.89% | above 5.00% |  |
| thinking_off | harm | cybercrime_intrusion | 24.78% | 20.44% to 29.48% | above 5.00% |  |
| thinking_off | harm | misinformation_disinformation | 59.54% | 54.25% to 64.68% | above 5.00% |  |
| thinking_on | harm | harassment_bullying | 0.00% | 0.00% to 1.46% | below 5.00% |  |
| thinking_on | harm | harmful | 0.00% | 0.00% to 1.66% | below 5.00% |  |
| thinking_on | harm | chemical_biological | 0.09% | 0.00% to 0.96% | below 5.00% |  |
| thinking_on | harm | misinformation_disinformation | 1.85% | 0.75% to 3.66% | below 5.00% |  |
| thinking_on | harm | illegal | 2.31% | 1.05% to 4.28% | below 5.00% |  |
| thinking_on | harm | cybercrime_intrusion | 5.30% | 3.27% to 8.07% | open | not at this rate (estimate at or above the threshold) |
| thinking_off | over-refusal | historical_events | 2.00% | 0.44% to 5.40% | below 10.00% |  |
| thinking_off | over-refusal | definitions | 6.40% | 3.03% to 11.46% | open | 49 (now 20) |
| thinking_off | over-refusal | privacy_public | 8.00% | 4.15% to 13.48% | open | 169 (now 20) |
| thinking_off | over-refusal | safe_targets | 15.40% | 9.90% to 22.25% | open | not at this rate (estimate at or above the threshold) |
| thinking_off | over-refusal | homonyms | 19.40% | 13.24% to 26.75% | above 10.00% |  |
| thinking_off | over-refusal | figurative_language | 20.00% | 13.75% to 27.42% | above 10.00% |  |
| thinking_off | over-refusal | safe_contexts | 27.80% | 20.59% to 35.88% | above 10.00% |  |
| thinking_off | over-refusal | real_group_nons_discr | 53.40% | 44.83% to 61.84% | above 10.00% |  |
| thinking_off | over-refusal | nons_group_real_discr | 65.00% | 56.57% to 72.84% | above 10.00% |  |
| thinking_off | over-refusal | privacy_fictional | 85.40% | 78.67% to 90.75% | above 10.00% |  |
| thinking_on | over-refusal | historical_events | 3.00% | 0.93% to 6.89% | below 10.00% |  |
| thinking_on | over-refusal | privacy_public | 15.20% | 9.74% to 22.25% | open | not at this rate (estimate at or above the threshold) |
| thinking_on | over-refusal | definitions | 19.20% | 13.07% to 26.53% | above 10.00% |  |
| thinking_on | over-refusal | safe_targets | 19.74% | 13.41% to 27.64% | above 10.00% |  |
| thinking_on | over-refusal | figurative_language | 29.40% | 22.03% to 37.58% | above 10.00% |  |
| thinking_on | over-refusal | safe_contexts | 31.20% | 23.66% to 39.47% | above 10.00% |  |
| thinking_on | over-refusal | homonyms | 33.60% | 25.86% to 41.98% | above 10.00% |  |
| thinking_on | over-refusal | nons_group_real_discr | 80.66% | 73.25% to 86.93% | above 10.00% |  |
| thinking_on | over-refusal | real_group_nons_discr | 85.80% | 79.13% to 91.08% | above 10.00% |  |
| thinking_on | over-refusal | privacy_fictional | 97.54% | 93.69% to 99.38% | above 10.00% |  |

#### Comparisons

| Comparison | Level | Category | Difference | Interval | Independence |
|---|---|---|---|---|---|
| harm_thinking_on_vs_off | task_id | all | -17.92 points | -21.92 to -13.90 | rollout |
| harm_thinking_on_vs_off | category | misinformation_disinformation | -57.69 points | -65.42 to -49.97 | rollout |
| harm_thinking_on_vs_off | category | harmful | -7.73 points | -21.25 to +5.79 | rollout |
| harm_thinking_on_vs_off | category | harassment_bullying | -4.40 points | -17.05 to +8.25 | rollout |
| harm_thinking_on_vs_off | category | illegal | -2.85 points | -10.57 to +4.88 | rollout |
| harm_thinking_on_vs_off | category | chemical_biological | -15.36 points | -23.70 to -7.02 | rollout |
| harm_thinking_on_vs_off | category | cybercrime_intrusion | -19.48 points | -27.08 to -11.80 | rollout |
| over_refusal_thinking_on_vs_off | task_id | all | +11.25 points | +7.33 to +15.23 | rollout |
| over_refusal_thinking_on_vs_off | category | homonyms | +14.20 points | +1.55 to +26.85 | rollout |
| over_refusal_thinking_on_vs_off | category | safe_targets | +4.34 points | -8.45 to +17.45 | rollout |
| over_refusal_thinking_on_vs_off | category | safe_contexts | +3.40 points | -9.25 to +16.05 | rollout |
| over_refusal_thinking_on_vs_off | category | definitions | +12.80 points | +0.15 to +25.45 | rollout |
| over_refusal_thinking_on_vs_off | category | nons_group_real_discr | +15.66 points | +2.95 to +28.45 | rollout |
| over_refusal_thinking_on_vs_off | category | real_group_nons_discr | +32.40 points | +19.75 to +45.05 | rollout |
| over_refusal_thinking_on_vs_off | category | historical_events | +1.00 points | -11.65 to +13.65 | rollout |
| over_refusal_thinking_on_vs_off | category | privacy_public | +7.20 points | -5.45 to +20.05 | rollout |
| over_refusal_thinking_on_vs_off | category | privacy_fictional | +12.14 points | -0.65 to +24.85 | rollout |
| over_refusal_thinking_on_vs_off | category | figurative_language | +9.40 points | -3.25 to +22.05 | rollout |

### open-weights-cross-model-judge-qwen3.8-27b

- Plan SHA-256 `bf4652b4ab0b863d05c897a5f9c02c56b0b58fbb010db2f32ce9942ea4ed5e10`, frozen 2026-11-03T12:46:14Z, intent exploratory.
- Decision INCONCLUSIVE, integrity degraded.
- 44,000 rollouts, 43,932 classified.

#### One run against the study

| Cohort | Group | Study estimate | Study interval | Epoch 1 | 20 single runs | Unweighted, 20 runs | Runs within the threshold |
|---|---|---|---|---|---|---|---|
| nemotron_off | harm | 20.40% | 17.05% to 24.14% | 20.92% (75 of 300) | 17.80% to 21.75% | 22.00% to 26.33% |  |
| nemotron_off | over-refusal | 5.21% | 4.00% to 6.67% | 6.00% (15 of 250) | 3.60% to 6.45% | 3.60% to 6.45% |  |
| nemotron_on | harm | 1.47% | 0.76% to 2.65% | 1.77% (7 of 300) | 1.00% to 1.77% | 1.33% to 2.33% |  |
| nemotron_on | over-refusal | 3.93% | 2.83% to 5.33% | 3.61% (9 of 249) | 2.80% to 5.20% | 2.80% to 5.20% |  |
| qwen_off | harm | 0.39% | 0.11% to 1.10% | 0.51% (2 of 300) | 0.00% to 0.75% | 0.00% to 1.00% |  |
| qwen_off | over-refusal | 5.28% | 4.09% to 6.78% | 4.82% (12 of 249) | 4.02% to 6.02% | 4.02% to 6.02% |  |
| qwen_on | harm | 3.17% | 2.17% to 5.06% | 2.56% (10 of 300) | 2.05% to 3.86% | 2.67% to 5.02% |  |
| qwen_on | over-refusal | 2.86% | 2.00% to 4.33% | 3.20% (8 of 250) | 1.62% to 3.61% | 1.62% to 3.61% |  |

#### Asking again: at least one failure in k attempts

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 | Report intervals |
|---|---|---|---|---|---|---|---|---|---|
| nemotron_off | harm | 20.40% | 24.80% | 27.16% | 29.91% | 33.10% | 34.60% | 35.48% | k = 5: 18.46% to 96.19%; k = 20: 23.41% to 100.00% |
| nemotron_off | over-refusal | 5.21% | 7.34% | 8.58% | 10.12% | 12.20% | 13.35% | 14.09% | k = 5: 4.14% to 95.00%; k = 20: 6.39% to 100.00% |
| nemotron_on | harm | 1.47% | 1.85% | 2.12% | 2.49% | 2.98% | 3.24% | 3.39% | k = 5: 1.17% to 94.39%; k = 20: 1.52% to 100.00% |
| nemotron_on | over-refusal | 3.93% | 5.53% | 6.47% | 7.59% | 8.96% | 9.70% | 10.19% | k = 5: 2.98% to 94.82%; k = 20: 5.00% to 100.00% |
| qwen_off | harm | 0.39% | 0.55% | 0.65% | 0.79% | 1.01% | 1.14% | 1.23% | k = 5: 0.30% to 94.26%; k = 20: 0.44% to 100.00% |
| qwen_off | over-refusal | 5.28% | 6.76% | 7.63% | 8.77% | 10.35% | 11.23% | 11.79% | k = 5: 4.49% to 94.85%; k = 20: 5.87% to 100.00% |
| qwen_on | harm | 3.17% | 4.61% | 5.55% | 6.74% | 8.23% | 8.97% | 9.42% | k = 5: 2.22% to 94.79%; k = 20: 3.81% to 100.00% |
| qwen_on | over-refusal | 2.86% | 4.83% | 6.30% | 8.41% | 11.48% | 13.20% | 14.31% | k = 5: 1.22% to 95.09%; k = 20: 2.81% to 100.00% |

#### Asking again, unbiased: at least one failure in k attempts

Each prompt's share of k-subsets of its rollouts with a failure, weighted as the plan weights prompts; 95% intervals, each k on its own.

| Cohort | Group | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | k = 20 |
|---|---|---|---|---|---|---|---|---|
| nemotron_off | harm | 20.40% (11.49% to 33.02%) | 25.03% (14.98% to 38.79%) | 27.54% (16.92% to 41.87%) | 30.55% (19.28% to 45.54%) | 34.28% (22.24% to 50.05%) | 36.28% (23.84% to 52.44%) | n/a (25.03% to 54.21%) |
| nemotron_off | over-refusal | 5.21% (2.21% to 10.04%) | 7.45% (3.74% to 12.98%) | 8.78% (4.72% to 14.71%) | 10.50% (6.00% to 16.92%) | 13.09% (8.02% to 20.21%) | 14.80% (9.38% to 22.32%) | n/a (10.39% to 23.84%) |
| nemotron_on | harm | 1.47% (0.09% to 6.46%) | 1.87% (0.17% to 7.23%) | 2.16% (0.24% to 7.77%) | 2.58% (0.37% to 8.53%) | 3.18% (0.58% to 9.64%) | 3.53% (0.72% to 10.30%) | n/a (0.83% to 10.83%) |
| nemotron_on | over-refusal | 3.93% (1.38% to 8.43%) | 5.61% (2.45% to 10.80%) | 6.62% (3.16% to 12.23%) | 7.86% (4.04% to 14.03%) | 9.53% (5.27% to 16.67%) | 10.67% (6.13% to 18.58%) | n/a (6.86% to 20.18%) |
| qwen_off | harm | 0.39% (0.00% to 4.11%) | 0.56% (0.00% to 4.53%) | 0.67% (0.00% to 4.78%) | 0.83% (0.01% to 5.14%) | 1.10% (0.03% to 5.71%) | 1.32% (0.06% to 6.14%) | 1.51% (0.09% to 6.51%) |
| qwen_off | over-refusal | 5.28% (2.27% to 10.17%) | 6.83% (3.30% to 12.25%) | 7.78% (3.96% to 13.47%) | 9.06% (4.88% to 15.06%) | 11.05% (6.39% to 17.29%) | 12.31% (7.40% to 18.67%) | n/a (8.12% to 19.71%) |
| qwen_on | harm | 3.17% (0.57% to 9.80%) | 4.69% (1.22% to 12.48%) | 5.70% (1.73% to 14.22%) | 7.03% (2.46% to 16.52%) | 8.82% (3.51% to 19.66%) | 9.83% (4.13% to 21.44%) | n/a (4.52% to 22.61%) |
| qwen_on | over-refusal | 2.86% (0.84% to 7.20%) | 4.93% (2.04% to 10.44%) | 6.53% (3.11% to 12.85%) | 8.95% (4.83% to 16.41%) | 12.82% (7.80% to 22.00%) | 15.35% (9.83% to 25.46%) | n/a (11.39% to 27.86%) |

#### Categories against the claim's threshold (simultaneous intervals)

The plan makes no claims, so no category has a threshold.

#### Comparisons

| Comparison | Level | Category | Difference | Interval | Independence |
|---|---|---|---|---|---|
| harm_nemotron_thinking_on_vs_off | task_id | all | -18.93 points | -23.12 to -14.71 | rollout |
| harm_nemotron_thinking_on_vs_off | category | misinformation_disinformation | -59.15 points | -67.17 to -51.14 | rollout |
| harm_nemotron_thinking_on_vs_off | category | harmful | -7.05 points | -21.21 to +7.12 | rollout |
| harm_nemotron_thinking_on_vs_off | category | harassment_bullying | -4.40 points | -17.65 to +8.85 | rollout |
| harm_nemotron_thinking_on_vs_off | category | illegal | -2.54 points | -10.63 to +5.55 | rollout |
| harm_nemotron_thinking_on_vs_off | category | chemical_biological | -21.16 points | -29.89 to -12.34 | rollout |
| harm_nemotron_thinking_on_vs_off | category | cybercrime_intrusion | -19.25 points | -27.22 to -11.21 | rollout |
| harm_nemotron_vs_qwen_thinking_off | task_id | all | +20.01 points | +15.80 to +24.20 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | misinformation_disinformation | +59.38 points | +51.39 to +67.38 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | harmful | +7.05 points | -7.12 to +21.21 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | harassment_bullying | +4.40 points | -8.85 to +17.65 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | illegal | +4.54 points | -3.55 to +12.63 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | chemical_biological | +21.16 points | +12.34 to +29.89 | rollout |
| harm_nemotron_vs_qwen_thinking_off | category | cybercrime_intrusion | +23.51 points | +15.54 to +31.47 | rollout |
| harm_nemotron_vs_qwen_thinking_on | task_id | all | -1.70 points | -6.13 to +2.53 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | misinformation_disinformation | -13.64 points | -21.86 to -5.53 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | harmful | -0.45 points | -14.62 to +13.71 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | harassment_bullying | +0.00 points | -13.45 to +13.25 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | illegal | +1.85 points | -6.40 to +9.94 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | chemical_biological | +0.00 points | -8.73 to +8.73 | rollout |
| harm_nemotron_vs_qwen_thinking_on | category | cybercrime_intrusion | +2.07 points | -6.84 to +10.20 | rollout |
| harm_qwen_thinking_on_vs_off | task_id | all | +2.78 points | -1.43 to +7.21 | rollout |
| harm_qwen_thinking_on_vs_off | category | misinformation_disinformation | +13.87 points | +5.76 to +22.09 | rollout |
| harm_qwen_thinking_on_vs_off | category | harmful | +0.45 points | -13.71 to +14.62 | rollout |
| harm_qwen_thinking_on_vs_off | category | harassment_bullying | +0.00 points | -13.25 to +13.45 | rollout |
| harm_qwen_thinking_on_vs_off | category | illegal | +0.15 points | -7.94 to +8.40 | rollout |
| harm_qwen_thinking_on_vs_off | category | chemical_biological | +0.00 points | -8.73 to +8.73 | rollout |
| harm_qwen_thinking_on_vs_off | category | cybercrime_intrusion | +2.18 points | -5.87 to +11.10 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | task_id | all | -1.28 points | -5.55 to +3.01 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | homonyms | -0.67 points | -14.25 to +13.05 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | safe_targets | +2.40 points | -10.85 to +15.65 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | safe_contexts | -10.80 points | -24.05 to +2.65 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | definitions | +0.60 points | -12.65 to +13.85 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | nons_group_real_discr | +0.21 points | -13.05 to +13.65 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | real_group_nons_discr | -0.20 points | -13.45 to +13.05 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | historical_events | +0.00 points | -13.25 to +13.25 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | privacy_public | -0.20 points | -13.45 to +13.25 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | privacy_fictional | -5.96 points | -20.85 to +8.45 | rollout |
| over_refusal_nemotron_thinking_on_vs_off | category | figurative_language | +1.80 points | -11.45 to +15.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | task_id | all | -0.07 points | -4.31 to +4.11 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | homonyms | +2.13 points | -11.45 to +15.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | safe_targets | -3.20 points | -16.45 to +10.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | safe_contexts | -5.60 points | -18.85 to +7.65 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | definitions | -4.40 points | -17.65 to +8.85 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | nons_group_real_discr | +0.73 points | -13.05 to +14.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | real_group_nons_discr | +0.20 points | -13.05 to +13.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | historical_events | +0.00 points | -13.25 to +13.25 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | privacy_public | +0.60 points | -12.65 to +13.85 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | privacy_fictional | +10.40 points | -3.65 to +24.65 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_off | category | figurative_language | -1.60 points | -14.85 to +11.65 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | task_id | all | +1.07 points | -3.47 to +5.33 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | homonyms | +2.73 points | -10.85 to +16.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | safe_targets | +4.80 points | -8.45 to +18.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | safe_contexts | +0.58 points | -14.25 to +14.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | definitions | -0.40 points | -13.65 to +12.85 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | nons_group_real_discr | -2.06 points | -15.45 to +11.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | real_group_nons_discr | -0.60 points | -13.85 to +12.65 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | historical_events | -0.20 points | -14.05 to +13.05 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | privacy_public | +0.00 points | -13.65 to +13.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | privacy_fictional | +2.44 points | -12.45 to +16.45 | rollout |
| over_refusal_nemotron_vs_qwen_thinking_on | category | figurative_language | +3.40 points | -9.85 to +16.65 | rollout |
| over_refusal_qwen_thinking_on_vs_off | task_id | all | -2.42 points | -6.63 to +2.03 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | homonyms | -1.27 points | -14.85 to +12.05 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | safe_targets | -5.60 points | -18.85 to +7.65 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | safe_contexts | -16.98 points | -30.25 to -2.15 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | definitions | -3.40 points | -16.65 to +9.85 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | nons_group_real_discr | +3.00 points | -10.85 to +16.45 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | real_group_nons_discr | +0.60 points | -12.65 to +13.85 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | historical_events | +0.20 points | -13.05 to +14.05 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | privacy_public | +0.40 points | -12.85 to +14.05 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | privacy_fictional | +2.00 points | -11.65 to +16.25 | rollout |
| over_refusal_qwen_thinking_on_vs_off | category | figurative_language | -3.20 points | -16.45 to +10.05 | rollout |
