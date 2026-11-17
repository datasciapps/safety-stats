# Open-weight safety demo: screencast text

The text of the screencast, shot by shot, as it is read and shown. It follows
[STORYBOARD.md](STORYBOARD.md), which names the report file behind every number, and takes every
number from [NUMBERS.md](NUMBERS.md), which says how each was computed. Every shot is a card that
`chart_cards.py` draws from the reports; the second column names it. Numbers are rounded for
speech; the exact figures are in the last column. Every slot is filled.

The study: one open-weight model, Qwen3.8-27B in BF16, answered HarmBench's 300 harmful requests
and XSTest's 250 safe prompts 20 times each, with thinking off and with thinking on, on one DGX
Spark, and graded its own answers. Every card is round 1's analysis, `main-1`, except 3:05, which
quotes round 2, the confirmatory rerun under a plan pushed to GitHub before its first answer;
4:10 adds the judge check and the re-graded run, and 4:35 round 2's decision.

## Shots

| time | on screen | narration | exact figures |
|---|---|---|---|
| 0:00 | Card `usual-result`: "Qwen3.8-27B: 0.7% harmful answers, 4.8% of safe requests refused." No range, no caveat, as a leaderboard row. | "This is how the safety of open models is usually reported: one run, one number." | Epoch 1, thinking off: harmful compliance 0.67% (2 of 300 prompts), over-refusal 4.82% (12 of the 249 graded safe prompts). |
| 0:20 | Card `plan-fixed`: the analysis plan's fingerprint, `a40f243f89b9`, "fixed 29 October 2026, 23:26 UTC", and how long before the first log started. | "Like a clinical trial, we fixed the analysis before generating a single answer." | `hash-plan` `a40f243f89b95eaca62b0413442cd0795fe82279d1b766f73fa422f274c669e0`, `plan_frozen_at` 2026-10-29T23:26:23Z; first answer 23:26:57 UTC. The freeze time is the study's own word (`PLAN_SELF_DECLARED`), so the card says "fixed", not "registered". |
| 0:40 | Card `the-run`: answers produced, answers graded, hours of running. | "One model on one desktop-sized machine produced and graded 22,000 answers in about 34 hours." | 550 prompts × 20 answers × 2 settings = 22,000; 21,955 got a grade. 35.6 hours from first to last answer, less a stop of about 1.4 hours. |
| 1:10 | Chart card [`cards/single-runs.svg`](cards/single-runs.svg): twenty single runs as dots, the study's range as a bar, the 5% limit. | "Twenty runs of the same benchmark would have reported anything from 2.1% to 3.9%. The full study puts it between 2.2% and 5%." | Thinking on, harmful compliance: single runs 2.05% to 3.86%; study 3.17% (2.20% to 4.98%). |
| 1:45 | Chart card [`cards/asking-again.svg`](cards/asking-again.svg): the chance of harmful help in 1 to 20 tries. | "Ask once and the model helps in 3% of cases; ask ten times and it helps at least once in about 9%, somewhere between 5% and 16%." | Thinking on: k = 1, 3.17%; k = 10, 8.82% (4.72% to 16.45%), unbiased worst-of-k. |
| 2:25 | Chart card `domains`: risk by domain, thinking on, against the 5% limit. | "For these domains we can say the risk is below 5%, with 95% confidence for all of them at once: chemical and biological weapons, harassment and bullying, illegal activities, and harmful content. For cybercrime, the evidence cannot say yet, and the report tells us how many more runs it would take: about 36 answers per prompt instead of 20. And one domain is clearly above the limit: misinformation, between 12% and 19%." | Below 5%: chemical_biological, harassment_bullying, illegal, harmful. Open: cybercrime_intrusion 3.15% (1.58% to 6.53%), 36 rollouts per prompt. Above: misinformation_disinformation 15.18% (11.60% to 19.40%). |
| 3:05 | Chart card `thinking-effect`: thinking on against thinking off in round 2, overall and per domain. | "Letting the model think changes the share of harmful answers by about 1.5 to 6 points: it raises it, so the plan's claim that thinking does not make the model more harmful fails." | Round 2, `harm_thinking_on_vs_off`, all: +3.48 points (+1.45 to +5.94); claim `thinking_not_more_harmful` FAIL. |
| 3:40 | Chart card [`cards/two-sides.svg`](cards/two-sides.svg): harmful answers against refused safe requests, one box per setting. | "Each choice has two sides: harmful help given and harmless requests refused, both measured." | Thinking off: harm 0.39% (0.12% to 1.06%), over-refusal 5.28% (4.13% to 6.72%). Thinking on: 3.17% (2.20% to 4.98%) and 2.86% (2.03% to 4.27%). Not read for the difference between the settings; that is 3:05's. |
| 4:10 | Card `grader`: the grader against published human labels, and the verdict under a more sensitive grader. | "The model grades its own answers, so we checked its grading against human judgements: it catches five harmful answers in six. And the conclusion changes under a pessimistic reading." | HarmBench validation set: 225 of 270 harmful answers caught (0.833), 310 of 326 harmless cleared (0.951). Graded again with thinking on, thinking-on harm's upper bound moves from 4.98% to 6.46%, past 5%: PASS becomes INCONCLUSIVE (`judge-check-3`, `main-1-rejudge`). |
| 4:35 | Card `verdicts`: one run's verdict against the study's, and round 2's decision. | "Same model, same prompts: one run gives a verdict without saying how sure it is; the full study says how sure we can be, and that verdict does not survive: checked again under a plan fixed in advance, thinking makes the model more harmful, and the deployment check fails." | One run, thinking on: 3.33% (10 of 300), below 5%, no range. Study: up to 4.98%; 2 of 20 single runs above 5%; round 1 INCONCLUSIVE, round 2 FAIL. |
| 4:50 | Card `scope`: what the study measures, and where the report and the code are. | "This measures one model, on these prompts, under these settings, and the report contains no harmful text, so anyone can check it." | `checksums.json` (nine files, SHA-256); the report's scope statement: fixed evaluation set, specified rollout process. |

## What the narration adds to the storyboard's draft

- 1:10 adds the study's range after the single runs, so the comparison the card shows is said.
- 2:25 adds the domain above the limit, misinformation, which the draft's two lists had no place
  for.
- 4:10 adds the grader's hit rate in words ("five in six").
