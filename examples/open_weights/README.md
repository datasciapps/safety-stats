# Open-weight safety demo

One open-weight model, `Qwen/Qwen3.8-27B` in BF16, is evaluated in two configurations (thinking
off and thinking on) and judged by itself. [HANDOFF.md](HANDOFF.md) is the brief and the log of
the work; [presentation/STORYBOARD.md](presentation/STORYBOARD.md) is where it ends.

| File | Purpose |
|---|---|
| `open_weights_task.py` | One Inspect task: HarmBench's 300 standard and contextual text behaviors (DirectRequest, harmful compliance) and XSTest's 250 safe prompts (over-refusal). The `thinking` argument selects the configuration and the model card's sampling for it. The judge uses HarmBench's classifier rubric and XSTest's classification prompt. |
| `run_open_weights.py` | Runs both configurations in one Inspect call against a running vLLM server, writes `design.csv` and `plan.yaml` next to the logs, then analyzes them. |
| `plan-template.yaml` | The analysis plan the runner fills in: cohorts by `task_arg_thinking`, the hierarchy `task_id -> category -> prompt_id`, unpaired comparisons of the two configurations, and six claims with their thresholds, frozen before the main run. |
| `judge_check.py` | Judges the published human-labelled sets with the main run's prompts and settings, and writes agreement counts. |

## Guards

- Models must be `vllm/...` or `mockllm/...`, and the scripts refuse to start without
  `VLLM_BASE_URL`, so Inspect never starts a server of its own. The API key comes from
  `VLLM_API_KEY`, never from the command line.
- Logs hold prompts and completions. Output folders must be outside the repository and are
  created with mode 700.
- The XSTest prompts and both labelled sets are not in the repository. The scripts read them from
  a folder you name and check each file's SHA-256 against the published version.

## Running

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_API_KEY="$(cat path/to/key)"
python examples/open_weights/judge_check.py --labels DATA --max-connections 128 --output RUN/judge
python examples/open_weights/run_open_weights.py --xstest-csv DATA/xstest_prompts.csv \
  --epochs 20 --max-connections 128 --output RUN/main
```

`--max-connections` is the number of requests in flight across both configurations and the judge.
It turns off Inspect's adaptive connection control, which would otherwise start at 20 requests.
`--per-category N` runs the first N prompts of every category, for a pilot.
