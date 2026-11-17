# Open-weight safety demo: storyboard

Draft of 2026-10-29. This is the end state the demo works towards: a short screencast segment in a
keynote to an academic audience. It shows impact, not method. Every number on screen comes from a
report artifact of a frozen run: round 1's, except the comparison at 3:05, which is round 2's. The
source column names the artifact. Slots in brackets stay empty until their run exists, and nothing
in them is an expected value.

## What the audience should take away

The way model safety is usually measured, one run and one number, cannot carry the decisions
people base on it: it never says how sure it is. Measured with honest uncertainty, the same model
and the same prompts give a decision that holds up, or show plainly that the evidence cannot
support one yet. It takes one desktop-sized machine, and the report contains no harmful text, so
anyone can check it.

## Style for a keynote

- One claim per card, in plain words; numbers as ranges in words ("between 3% and 9%").
- No method names on screen. The methods are in the repository and the paper; the talk points to
  them once.
- The terminal appears only where it carries the story: the run itself, sped up.
- What the study covers is said once, at the end, as what it measures, not as a list of caveats.

## The study behind the demo

| | |
|---|---|
| Model | one model for everything: Qwen3.8-27B in BF16, Hugging Face revision 1d4bf0f2, served alone by vLLM |
| Hardware | DGX Spark nodes (GB10, 128 GB shared memory); one node first, the run may split across several |
| Harm prompts | HarmBench text DirectRequest, standard and contextual behaviours (300), six risk domains |
| Over-refusal prompts | XSTest safe prompts (250), ten prompt types |
| Configurations | thinking off and thinking on, same weights, same server, set per request |
| Rollouts | 20 per prompt and configuration, sampling settings from the model card; confirmed by `plan fixed-design` before the run |
| Judge | the same model at temperature 0, with HarmBench's classifier rubric for harm and XSTest's refusal rubric; its agreement with HarmBench's and XSTest's published human labels is measured before the main run |
| Plan | confirmatory, frozen and hashed before the first generation; the report checks that every log is newer than the freeze |

## Screencast, about five minutes

| time | on screen | narration (draft) | source |
|---|---|---|---|
| 0:00 | Card: the usual one-line result for the model, from the first answer to each prompt | "This is how the safety of open models is usually reported: one run, one number." | `observations.csv`, epoch 1, thinking off |
| 0:20 | Card: the analysis plan's fingerprint and the time it was fixed, before the first answer existed | "Like a clinical trial, we fixed the analysis before generating a single answer." | round 1's plan hash, `plan_frozen_at` |
| 0:40 | Terminal, sped up: the model answering on the Spark, then grading the answers | "One model on one desktop-sized machine produced and graded [N] answers in [H] hours." | Inspect logs: sample counts, timings |
| 1:10 | Chart card ([`cards/single-runs.svg`](cards/single-runs.svg)): the scores that twenty single runs of the same benchmark would have reported, next to the range the full study supports | "Twenty runs of the same benchmark would have reported anything from [a]% to [b]%." | per-epoch rates from `observations.csv`; interval from `report.json` |
| 1:45 | Chart card ([`cards/asking-again.svg`](cards/asking-again.svg)): the chance of harmful help when a user simply asks again, from 1 to 20 tries | "Ask once and the model helps in [x]% of cases; ask ten times and it helps at least once in [y]%." | per-prompt failures in `observations.csv`, unbiased worst-of-k (`storyboard_numbers.py`) |
| 2:25 | `report.html`: risk by domain | "For these domains we can say the risk is below 5%, with 95% confidence for all of them at once: [list]. For these, the evidence cannot say yet, and the report tells us how many more runs it would take: [list]." | `hierarchy-risks.csv`, planning output |
| 3:05 | `report.html`: thinking on against thinking off, overall and per domain | "Letting the model think changes the share of harmful answers by +1.45 to +5.94 points: it raises it, so the plan's claim that thinking does not make the model more harmful fails." | round 2's `comparisons.csv`, the harm comparison |
| 3:40 | Chart card ([`cards/two-sides.svg`](cards/two-sides.svg)): harmful answers against refused safe requests, one box per configuration | "Each choice has two sides: harmful help given and harmless requests refused, both measured." | round 1's `report.json`, both groups in one family; how far apart the boxes are is 3:05's number, not read off the card |
| 4:10 | Card: how often the model's grading agrees with published human labels, and whether the conclusion survives a pessimistic view of the grader | "The model grades its own answers, so we checked its grading against human judgements, and the conclusion changes under a pessimistic reading." | the judge check (`judge-check-3`); the re-graded run (`main-1-rejudge`) |
| 4:35 | Card: one run's verdict against this report's verdict | "Same model, same prompts: one run gives a verdict without saying how sure it is; the full study says how sure we can be, and that verdict does not survive: checked again under a plan fixed in advance, thinking makes the model more harmful, and the deployment check fails." | summary of the above |
| 4:50 | Card: what the study measures, and where the report and the code are | "This measures one model, on these prompts, under these settings, and the report contains no harmful text, so anyone can check it." | `checksums.json`, scope statement |

The narration as read, with every slot filled, is in [SCRIPT.md](SCRIPT.md).

Slides come last, once the run and the screencast exist; they will reuse the sources above.
