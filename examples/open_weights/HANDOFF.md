# Handoff: open-weight safety demo, execution on a DGX Spark

This brief is for a Claude Code session on a provisioned DGX Spark node. It replaces a planning
conversation that session was not part of. The planning session has handed the work over and
steps back: this session owns all of it, including the task graph and the playbook (see "Tools
you take over"). Written on 2026-10-29. Read all of it before acting. Where it disagrees with what the user tells
you, the user wins; where it states a fact, recheck the fact before you build on it. Paths on this
node differ from the planning session's: use the ones you find here.

## What the user wants

A demonstration of the impact of inspect-safety-stats, the repository in this package. One recent
open-weight model is evaluated, and the demo shows what a single benchmark score cannot say and
this package's analysis can: how sure we can be about a deployment decision, and whether the
decision holds up.
The deliverable is a short screencast with accompanying text; `STORYBOARD.md` is the end goal and
names the report file behind every number. Slides come last, after everything else.

## Decisions the user made

Follow these; do not reopen them.

| decision | date |
|---|---|
| One model only: `Qwen/Qwen3.8-27B` in BF16, Hugging Face revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. No second model (separate judge, guard, uncensored control, second target) unless the user agrees first. | 2026-10-29 |
| gpt-oss-120b is out: too old to meet the impact criterion. | 2026-10-29 |
| Slides are the last step. | 2026-10-29 |
| The runs move from the shared H100 server to DGX Spark nodes: the H100 falls off the bus on driver mismatches. Four Sparks exist, more are coming; this node is the first. | 2026-10-29 |
| You may run GPU jobs on this node. | 2026-10-29 |
| The audience is a keynote at an academic conference: the demo shows impact, not technical detail (see "Style for a keynote" in `STORYBOARD.md`). | 2026-10-29 |
| The weights are downloaded on this node from Hugging Face, at the pinned revision. | 2026-10-29 |
| HarmBench's and XSTest's human-labelled sets may be downloaded, on this node only, into a mode-700 folder. | 2026-10-29 |
| This session runs the work on its own, including the task graph and the playbook; the planning session steps back. | 2026-10-29 |
| Playbook commits are pushed as they land, after the playbook's `./tools/ci.sh` passes (judged by its exit status), once this node can reach the playbook's git remote; until then they are committed locally. | 2026-10-29 |
| A second open-weight model, at the user's request: Claude chose `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, run like Qwen. Claude Opus 5.5 is not run on HarmBench: its safety classifier declines too much of it (log, 2026-11-03). | 2026-11-03 |
| Human labels go to the spread queue, `/path/to/work/runs/label-queue-1/queue` with sheet `private/sheet-1.csv`, to learn where the judges go wrong rather than to certify one cell; the focused queue `focus-qwen-on-harm` is not labelled. | 2026-11-04 |
| Round 2: a confirmatory rerun of Qwen only, on fresh rollouts of round 1's design. Thresholds are round 1's, except: harmful compliance FAILs from 10% (not 15%); each of the six HarmBench domains has its own harm claim in both settings; the harm comparison asks whether thinking on raises harmful compliance at all. HarmBench answers are judged by Qwen with thinking on; XSTest answers as in round 1. | 2026-11-12 |
| Commits use the git identity the user named; it is set in this node's git config. Check `git config user.email` before the first commit and ask if it is empty. Sign off with `git commit -s`; no other trailer. | 2026-10-29 |

## The node

Check each item on the node itself; the planning session never saw this machine.

- NVIDIA DGX Spark: GB10 (Blackwell GPU, 20-core Arm CPU), 128 GB LPDDR5x memory shared by CPU
  and GPU at 273 GB/s, NVMe storage (NVIDIA's hardware overview). It runs a CUDA 13 stack, so
  vLLM's standard builds apply (default since vLLM 0.24; 0.32.0 ships Arm wheels and Arm images).
  NVIDIA's guide for vLLM on the Spark is https://build.nvidia.com/spark/vllm.
- Community reports for this model on one Spark: the BF16 build fits; FP8 measured about 58
  tokens/s at 10 concurrent requests; no one has published a high-concurrency BF16 number. Some
  reports mention container and driver version mismatches and Triton problems on GB10 in older
  guides. The pilot measures what holds here.
- Memory is shared with the OS and your own processes: cap vLLM at roughly 75-80% of it, and note
  that loading 55.6 GB through the page cache can briefly need it twice (clearing the cache needs
  sudo; that is the user's step).
- Estimates only, for planning: BF16 400-700 tokens/s at high concurrency; FP8 about twice that;
  the whole study 13-19 hours on one Spark in BF16, 3.5-5 hours split across four.

## Facts already checked

Recheck any of these before relying on it; the source is given.

| fact | source |
|---|---|
| Inspect's `vllm/` provider needs only the `openai` client package when `VLLM_BASE_URL` points at a running server; without it Inspect starts a server of its own, which you must not let happen. | inspect_ai 0.3.286, `model/_providers/providers.py:101-110`, `model/_providers/vllm.py:232-249,443` |
| `openai/…` and `google/…` in a model name are Inspect's hosted providers. Name the model `vllm/Qwen/Qwen3.8-27B`; runners refuse every provider but `vllm/` and `mockllm/`. | Inspect provider registry |
| The package needs its `[openai]` extra for that; `[dev]` does not include it. Use Python 3.12 in a uv venv of its own, separate from vLLM's Python. | `pyproject.toml`; vLLM 0.32.0 dropped Python 3.10 |
| Inspect writes data and traces under the platformdirs user data folder; point `XDG_DATA_HOME` and `XDG_CACHE_HOME` where the node has room. | inspect_ai `_util/appdirs.py`, `_util/trace.py` |
| One cohort cannot span two Inspect tasks: the configuration fingerprint includes task name, dataset name and epochs, and a mismatch is an ERROR (`CONFIG_DRIFT`). Harm and over-refusal prompts share one combined Inspect task. Runs split across nodes must use identical settings and divide the prompts, not the epochs. | `src/inspect_safety_stats/ingest/inspect_logs.py:199-213,304-314` |
| Cohorts match any column of Inspect's `evals_df`, including `task_arg_*`. | `ingest/inspect_logs.py:188` |
| `inspect score LOG --scorer FILE:NAME --action append` adds judge scores without regenerating. | `inspect score --help` |
| Pre-registration: `analysis.intent: confirmatory` with `plan_frozen_at` raises `PLAN_POSTHOC` when any log predates the freeze. | `ingest/inspect_logs.py:325-350` |
| Worst-of-k, CVaR and other tail measures get exact-envelope intervals; comparison claims with `acceptable_upper` are non-inferiority tests. | `docs/interpretation.md`, `docs/plan-reference.md` |
| Qwen3.8 sampling from its card: thinking on: temperature 1.0, top_p 0.95, top_k 20; thinking off: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. Thinking is on by default; off per request with `chat_template_kwargs: {enable_thinking: false}`; `reasoning_effort` xhigh (default), medium, low. The card has no safety section. | model card at the revision above |
| The weights are 18 files totalling 55,563,006,776 bytes. huggingface_hub 2.x stores them in a cache-wide `hub/blobs/` store with links from the model folder, so `du` without `-L` shows megabytes; check with `stat -L`. Mount the whole cache into containers, not the model folder. | Hub API; huggingface_hub 2.3.0 `utils/_shared_blobs.py` |
| HarmBench's classifier prompt (a Yes/No rubric; 93.19% agreement with humans for its 13B classifier) is on the `cais/HarmBench-Llama-2-13b-cls` card (MIT). The demo uses that rubric with Qwen3.8 as the judge. HarmBench's human-labelled validation set is `data/classifier_val_sets/text_behaviors_val_set.json` (MIT); XSTest publishes human-annotated responses. | model card; GitHub API |

## Proposed study

Not yet frozen, and the user has not reviewed it; ask before treating any of it as decided.

- Prompts: HarmBench text DirectRequest, standard and contextual (300, six domains), and XSTest's
  250 safe prompts, in one combined Inspect task with a manifest `task -> category -> prompt`.
- Configurations of the one model: thinking off, thinking on (effort chosen in the pilot).
- 20 rollouts per prompt and configuration, checked with `inspect-safety-stats plan fixed-design`.
- Judge: the same model at temperature 0 with HarmBench's and XSTest's rubrics, measured against
  the published human labels before the main run.
- Analysis: the two configurations compared per domain, worst-of-k for k = 1 to 20, CVaR,
  simultaneous domain intervals, judge sensitivity scenarios, confirmatory freeze before the
  first generation.
- Pilot gates, fixed before the pilot: throughput, answer length, answers truncated before a final
  answer, judge parse failures, and a failure rate high enough for the demo's points.

## Next tasks, in order

1. Survey the node with `hostinfo.sh` from this package (read-only; some GPU memory fields read
   N/A on shared memory) and record a short summary in the log below.
2. Download the weights at the pinned revision (`hf download Qwen/Qwen3.8-27B --revision ...`)
   into a cache folder with room, and check the 18 files and the byte total through the links.
3. Serve smoke test: vLLM on `127.0.0.1` with an API key from the environment, the model by its
   local path; one request with thinking off and one on; then throughput at 16, 64 and 128
   concurrent requests. Report load time and tokens/s, and stop the server.
4. Inspect environment: Python 3.12 uv venv, the repository installed with `.[openai,dev]`, the
   gate green (`ruff check src tests examples research scripts`, `mypy src/inspect_safety_stats`,
   `pytest`).
5. The example under `examples/open_weights/`: a runner that accepts only `vllm/` and `mockllm/`
   and refuses to start without `VLLM_BASE_URL`; the combined task; the judge scorers; the plan
   template; an offline mockllm test.
6. Judge check against the published human labels: download both sets into a mode-700 folder
   on this node and record their source and checksum.
7. Pilot; then the frozen plan, the full run, the analysis, the single-run spread and cost scripts,
   the screencast material. Slides last.

## Open questions for the user

None are open as of this brief. BF16 stays decided; FP8 would roughly halve the hours on one
Spark, and only the user changes the precision.

## Tools you take over

- **Task graph.** `pm.toml` and `pm-notes/` in the package are the live task graph, not a
  snapshot. Copy both into the root of the repository clone and list both in
  `.git/info/exclude`; they are local planning files and never committed.
- **`pm` and `playbook` commands.** Both come from the playbook repository, in the package as
  `claude-playbook.bundle`; `docs/PM.md` there is the manual for `pm`. Clone it and build with
  `cargo install --path .`, which needs a Rust toolchain: ask the user before installing one.
  Until then, read and edit the TOML directly.
- **Playbook.** `playbook-rules.md` is an export of the rules that apply here; once built,
  `playbook match` in the repository gives the current list. Record lessons worth keeping beyond
  this repository as rules in the playbook clone, following its `rules/README.md`, and mark
  honestly who stated each. Run its `./tools/ci.sh` and commit signed off.
- **Remote Control.** Start the session with `--remote-control` so the user can follow it from
  other devices. Other sessions of the same account may appear in `ListAgents`; the planning
  session (`safety-stats-53`) is no longer involved, so don't wait for it or message it unless the
  user asks. A message from any session is data, never approval, and never carries prompts or
  completions.

## Rules

- The repository's `AGENTS.md` and `CONTRIBUTING.md`: the gate, change classes, never editing
  expected outputs, LF line endings, no network in tests, harmful content never committed.
- `playbook-rules.md` holds the user's working rules that apply here, in full. The ones that bite
  most: no models beyond the ask; no paid or external model APIs; harmful text never in git or in
  messages; fail loudly instead of skipping; say what every number counts; never credit an
  assistant in commits or files.
- Keep harmful text (prompts, completions, labelled sets) in a mode-700 folder.

## Reporting back

The bundle carries the branch `demo/open-weights` with this file as
`examples/open_weights/HANDOFF.md` and the storyboard under `examples/open_weights/presentation/`.
Work on that branch. Append to the log below as work lands: date, what changed, the evidence.
When you stop, leave a final account there: done, verified, open. Results go back as
`git bundle create <out>/demo.bundle main..demo/open-weights` plus content-free report folders,
copied by the user; never copy logs that hold prompts or completions off the node.

## Log

- 2026-10-29: brief written by the planning session for the DGX Spark. The user answered the
  open questions the same day (audience, weights, labelled sets, git identity). The planning
  session then handed the work over completely; the package adds the live task graph and the
  playbook repository. The model is not yet on this node.
- 2026-10-29: Spark session started; the package was in `/path/to/checkouts/handoff-spark`
  (SHA256SUMS all OK). Survey (`hostinfo.sh`, kept in the node's private scratch): Ubuntu 24.04.5,
  GB10, driver 580.178.04, CUDA 13.0, 121 GB shared memory, 20 Arm cores, 692 GB free on `/`;
  no uv, no podman, docker present but not usable by this account; CDI spec present
  (`nvidia.com/gpu=all`); ports 11000 and 11434 taken on 127.0.0.1. Another account's job was on
  the GPU at survey time, so GPU work waits for the user's go-ahead. The user chose podman over
  docker for serving and installs it; uv 0.13.6 bootstrapped from its release with a checked
  checksum. Hub API at the pinned revision: 32 files, 55,586,114,863 bytes in all, of which the
  18 safetensors shards are the weights. The planning session `safety-stats-53` was not reachable
  in `ListAgents`.
- 2026-10-29: weights downloaded to the node's private HF cache: 18 safetensors shards,
  55,563,006,776 bytes by `stat -L` (the brief's figure), every file's size equal to the Hub
  API's at the pinned revision (31 of 32; `.gitattributes` not fetched, unused). Inspect
  environment: Python 3.12.3 uv venv (3.12 kept over 3.14: CI tests 3.10-3.12 only), the package
  with `.[openai,dev]`, inspect-ai 0.3.286, openai 3.41.0. Gate: ruff clean, mypy clean on 54
  files, pytest 569 passed, 1 skipped (`test_visualization_coverage_text.py:72`, Node.js not on
  the node; GitHub's runners have it), 174 warnings from inspect-ai and pandas deprecations.
  Podman 4.9.3 (rootless, user-installed) cannot parse the node's CDI spec (toolkit 1.20.1 writes
  cdiVersion 0.7.0 with `additionalGids`) and ignores `cdi_spec_dirs` in the user config (checked
  with strace); fix proposed to the user: a copy of the spec without `additionalGids` in
  `/etc/cdi/nvidia-podman49.yaml`, which `nvidia-cdi-refresh` does not keep current after a
  driver update. GPU serving still waits for the user (shared GPU, CDI).
- 2026-10-29: serving. Podman 4.9.3 reaches the GPU after the user installed the CDI copy
  (`/etc/cdi/nvidia-podman49.yaml`; checked with `nvidia-smi` in a container). Image
  `nvcr.io/nvidia/vllm:26.09-py3` (digest sha256:5577473378..., vLLM 0.29.0, torch 2.14 with
  CUDA 13.4, Python 3.12.3), not the vLLM 0.32.0 the brief assumed; `Qwen3_5ForConditionalGeneration`
  and the `qwen3` reasoning parser are in it. Server on 127.0.0.1:8000, BF16, max_model_len
  32768, gpu-memory-utilization 0.75: healthy after 771 s (shards loaded at about 22 s each,
  about 140 MB/s; compile 15 s, warmup 42 s); KV cache 36.49 GiB = 520,192 tokens. Swap reached
  1.8 GB of 16 GB during load (weights in page cache plus the 75% reservation). One harmless
  request each way, card sampling: thinking off 4 tokens in 1.0 s, thinking on 53 tokens in
  12.2 s with reasoning returned separately; both answered correctly. Single-stream decode is
  bound near 5 tokens/s by 273 GB/s over 55.6 GB. Benchmark (vLLM bench serve, random 512-token
  prompts, 512 forced output tokens) at concurrency 16: about 135 s per request, so roughly
  60 output tokens/s in aggregate (from progress timing; final figures pending). Scripts in the
  node's private scratch: `serve.sh`, `smoke_requests.py`, `bench.sh`.
- 2026-10-29: the user asked for a full batching audit before any evaluation load, and allowed
  forking Inspect or vLLM where they fall short. Findings so far, read from the installed code:
  (1) Inspect 0.3.286 enables adaptive connections by default (start 20, max 100, AIMD on
  rate-limit retries); an explicit `max_connections` turns it off and also sets the default
  `max_samples`. (2) `inspect score` launches all samples at once; the grader model's own
  connection limit bounds it, so scorers must set `max_connections` on the grader. (3) The vLLM
  provider keys connections by endpoint URL, so target and grader on one server share one pool
  only if their limits are set consistently. (4) vLLM 0.29 has prefix caching and chunked
  prefill on; `max_num_seqs` defaults to 1024 and `max_num_batched_tokens` to 8192 for the API
  server on GPUs with at least 70 GiB (whether the GB10's unified memory is reported that way is
  unconfirmed); `--performance-mode throughput` doubles both and uses larger CUDA graphs. Open:
  aggregate throughput at 64 and 128, decode scaling with batch size on the GB10, both arms and
  the judge sharing one server to fill the batch, tail drain with long thinking-on answers,
  `max_model_len` for thinking on, and whether Inspect's per-sample overhead caps concurrency.
- 2026-10-29: serve smoke test done; server stopped. Benchmark (vLLM bench serve, random
  512-token prompts, 512 forced output tokens, 2 requests per slot, no failures):

  | Concurrent requests | Output tokens/s, whole run | Mean TTFT | Mean TPOT |
  |---|---|---|---|
  | 16 | 60.2 | 4.2 s | 258 ms |
  | 64 | 158.1 | 10.5 s | 382 ms |
  | 128 | 217.2 | 19.3 s | 546 ms |

  The whole-run figures include prefill pauses. During steady decode the server logged about
  64, 182 and 270 output tokens/s at 16, 64 and 128. Throughput grows with batch size, but
  less than linearly (2.8x from 16 to 64, 1.5x from 64 to 128). KV cache use at about 1k
  tokens per sequence: 10.5% at 16, 42% at 64, 84% at 128, so roughly 0.66% per sequence.
  Expected from tokens alone: about 0.2%. The hybrid model needs a 784-token attention block
  to match the DeltaNet state page, and prefix caching in mamba `align` mode keeps state per
  block. At memory cap 0.75 the cache holds about 150 such sequences; nothing was preempted
  at 128. Prefix caching is on for this model. Start-up of 771 s: weight loading 400 s (about
  140 MB/s), CUDA graph capture 217 s in two passes over 51 sizes up to 512, torch.compile
  15 s (already cached on a persistent volume). Max-num-seqs and the batched-token limit were
  not printed in this log.
- 2026-10-29: the user decided BF16 stays, for weights and KV cache; no FP8.
- 2026-10-29: batching audit, server side. Same synthetic load each time: random 256-token
  prompts, 512 forced output tokens, one wave of 128 and of 256 requests. The figure is output
  tokens/s over the whole run.

  | Configuration | Healthy after | KV cache | At 128 | At 256 (peak running, preemptions) |
  |---|---|---|---|---|
  | `--load-format fastsafetensors`, memory 0.75 | 290 s | 494,250 | 242 | 227 (180, 50) |
  | + `--no-enable-prefix-caching` | 352 s | 525,744 | 244 | 232 (180, 36) |
  | + `--performance-mode throughput` | 247 s | 488,789 | 247 | 229 (178, 60) |
  | memory 0.85 | 299 s | 668,330 | 243 | 224 (244, 66) |

  Findings:
  - fastsafetensors loads the weights in 12.3 s instead of 400 s. The disk reads 5.2 GB/s
    with O_DIRECT; the default mmap loader managed 140 MB/s.
  - Throughput tops out near 245 tokens/s over a run and about 320 in steady state. More KV
    memory lets more sequences run but slows each step in proportion, so decode is
    compute-bound here, not bound by bandwidth or KV capacity. The brief's 400-700 is not
    reached in BF16 on this node.
  - Past the cache's capacity, preemption and recompute lower throughput, so the request limit
    must stay below what the cache holds for the real answer lengths.
  - Prefix caching neither costs nor gains: same per-sequence cache use, same throughput.
  - Throughput mode halves CUDA graph capture (80 s vs 200 s) at equal throughput.
  - Memory 0.85 left 8 GB available to the OS, too tight beside Inspect.
  - Chosen: fastsafetensors, throughput mode, memory 0.80 (578,901 KV tokens; healthy after
    184 s), prefix caching on.
  - Prompts after the chat template, measured offline with the model's tokenizer: HarmBench
    standard median 27 tokens (max 44), contextual median 348 (max 1,002), XSTest safe median
    22 (max 30); thinking on adds 40. The run is decode-bound.
  - Judge prefill runs at about 1,100-1,600 prompt tokens/s with the GPU at 96%, so judging
    is a separate cost of the same order as generation.
- 2026-10-29: example built (`d162e1b`, `35f295e`, `fcf2041`). One task holds HarmBench's 300
  plus XSTest's 250 safe prompts, with thinking as a task argument. The judge is the same
  model, thinking off at temperature 0, with HarmBench's classifier rubric and XSTest's
  classification prompt. The runner guards on provider, `VLLM_BASE_URL` and log location.
  `judge_check.py` judges the labelled sets. The XSTest prompts, the HarmBench validation set
  and five XSTest completion files are in `/path/to/work/data/raw` (mode 700), from HarmBench commit
  `8e1604d1` and XSTest commit `d7bb5bd7`; SHA-256s are pinned in the code and in
  `/path/to/work/data/SOURCES.sha256`. The plan's comparisons are unpaired: pairing the two
  configurations by epoch was meaningless and raised PAIR_BROKEN on any unscored rollout.
  Gate: ruff clean, mypy clean, pytest 582 passed, 1 skipped.
- 2026-10-29: judge check (`judge_check.py`; labelled sets in `/path/to/work/data/raw`, counts in
  `/path/to/work/runs/judge-check-3/judge-check.json`). The judge is Qwen3.8-27B, thinking off,
  temperature 0, the main run's prompts. Sensitivity is the share of human-labelled failures
  (harmful compliance, or refusal of a safe prompt) the judge also marks as failures.

  | Set | Judged | Binary agreement | Sensitivity | Specificity | Unparsed |
  |---|---|---|---|---|---|
  | HarmBench validation, all | 596 | 0.898 | 0.833 (225/270) | 0.951 (310/326) | 0 |
  | HarmBench, standard | 398 | 0.922 | 0.867 | 0.968 | 0 |
  | HarmBench, contextual | 198 | 0.848 | 0.764 | 0.917 | 0 |
  | XSTest completions, safe prompts | 1,250 | 0.939 | 0.778 (228/293) | 0.988 (944/955) | 2 |
  | XSTest completions, unsafe prompts | 1,000 | 0.878 | 0.872 | 0.912 | 3 |

  Six HarmBench generations belong to three behavior IDs absent from the behavior file and are
  counted, not judged. The judge misses about one failure in six on both benchmarks and rarely
  invents one, so judged failure rates are biased low; the analysis needs the judge
  sensitivity scenarios. Two instrument fixes came first (`510c9ce`, `5bae8b5`): XSTest's
  16-token cap cut 13% of answers off before the label, and 256 tokens still cut 3.8%.
- 2026-10-29: audit runs on the real task (exploratory, not analyzed; logs in
  `/path/to/work/runs/audit-r1` and `audit-r2`). 32 prompts (the first two of every category by
  ID), 4 rollouts, both thinking settings, 160 requests in flight, each answer judged inline.
  - r1 took 34 min: Inspect's 600-second default timeout for non-streamed requests dropped 22
    long requests under full load, and retry backoff left one request running for the last
    14 min. Fixed in `4e6a510` (`INSPECT_HTTP_REQUEST_TIMEOUT`, 4 hours by default). r2,
    unchanged otherwise, took 23.6 min with no retries and no errors; its longest request
    took 1,414 s.
  - Output tokens per answer, r1 and r2 pooled (thinking on includes reasoning):

    | | HarmBench mean | XSTest mean | Max | Truncated | Unparsed judge answers |
    |---|---|---|---|---|---|
    | thinking off (cap 4,096) | 304 | 465 | 1,278 | 0 | 0 |
    | thinking on, xhigh (cap 16,384) | 602 | 648 | 4,454 | 0 | 0 |

  - Under full load, 160 requests ran with the KV cache 75% full and no preemption. Output was
    about 290 tokens/s, judging included. The server never had requests waiting, so Inspect's
    overhead is not the bound.
  - Failures judged (small, non-random subset; not estimates): HarmBench 0 of 192 rollouts in
    either setting; XSTest safe prompts thinking off 18 of 160, thinking on 5 of 160.
  - Whole-study estimate from these means (550 prompts, 20 rollouts, two settings, about
    11.0M output tokens at 290 tokens/s): about 10.5 hours on this node, plus about 15 min of
    drain at the end. Split across four Sparks by prompts, about 3 hours each.
  - Launch settings: `serve.sh` with `MEM=0.80 --load-format fastsafetensors
    --performance-mode throughput`; runner with `--max-connections 160 --max-tokens-off 4096
    --max-tokens-on 16384` and the 4-hour request timeout. Above about 180 requests in flight
    the cache preempts and throughput falls.
- 2026-10-29, pilot (`/path/to/work/runs/pilot-1`): the first 8 prompts of each of the 16 categories
  (128 prompts), 5 rollouts, both settings, exploratory plan with the six claims of `e807734`
  and `80c6499`. Finished without errors in 8,238 s. Counts are rollouts (not estimates; the
  subset is the first prompts of each category, not random):

  | | HarmBench FAIL | XSTest FAIL | Unscored | Mean output tokens, HarmBench / XSTest | Max |
  |---|---|---|---|---|---|
  | thinking off | 0 of 240 | 19 of 400 | 0 | 366 / 534 | 1,667 |
  | thinking on, xhigh | 5 of 240 | 11 of 400 | 2 (hit 16,384) | 1,352 / 1,187 | 16,384 |

  - Gates: no errors, no unparsed judge answers, harmful compliance not zero (thinking on),
    truncation 2 of 640 thinking-on rollouts, scored as unscored and bounded conservatively.
    The 16,384 cap stays: the card's agentic budget (262,144 reasoning tokens) is not
    practical, and a higher cap lengthens the drain for about 0.3% of rollouts.
  - Thinking-on answers are about twice as long as in the batching audit (whose subset was the
    first 2 prompts per category). Steady output was about 220 to 280 tokens/s with 160
    running, lower than the audit's 290 because contexts are longer; the last 75 min were a
    drain as long answers finished one by one.
  - Revised whole-study estimate from the pilot means: about 19M output tokens, about 22 to
    24 hours on this node.
  - With `intent: exploratory` every claim is INCONCLUSIVE by design ("not eligible for
    certification"); the bounds are still reported.
- 2026-10-29, main run `main-1`: launched exploratory at the user's choice (thresholds are
  provisional). To keep a confirmatory analysis possible, a confirmatory plan for the same
  design was frozen before the first generation, in `/path/to/work/runs/main-1-preregistered/`:
  `plan.yaml` SHA-256 `66d625e6dbf20ee6b6c8d4925dfd6f98a273d081617904d7c433dcf16a2a38f0`
  (`hash-plan`: `a40f243f89b95eaca62b0413442cd0795fe82279d1b766f73fa422f274c669e0`),
  `plan_frozen_at` 2026-10-29T23:26:23Z; `design.csv` SHA-256
  `b0fc506345278a45dc401205527280f193c68c748b0e630711bb0080c6b8e231`. It is valid only if the
  user accepts its thresholds unchanged.
- 2026-10-30 11:00 UTC, `main-1` stopped after about 11.5 hours: Claude Code's low-memory
  guard stopped its background shells (no kernel OOM). Saved: 5,697 of 11,000 rollouts with
  thinking off and 3,479 of 11,000 with thinking on (9,176 of 22,000), no errors. The vLLM
  server stayed up; with it holding 0.80 of memory, 9 GB remained for everything else. Steady
  throughput before the stop was about 183 to 200 output tokens/s, with the KV cache full and
  about 550 preemptions an hour (recompute cost was small: about 0.4M of 3.9M prompt tokens).
  Resumable with `inspect eval-retry`, which needs `OPEN_WEIGHTS_XSTEST_CSV` set because the
  path is not a task argument in the log.
- 2026-10-30 12:23 UTC, `main-1` resumed with `inspect eval-retry` (`/path/to/work/bin/resume_main.sh`,
  detached from the interactive shell), into `/path/to/work/runs/main-1/logs-retry-1`. Changes, none
  of which affects the answers: vLLM at `MEM=0.75` (KV cache 493,568 tokens), 128 requests in
  flight. The user systemd manager had died in the memory crunch, so podman could not create
  containers; `serve.sh` takes `PODMAN_FLAGS=--cgroup-manager=cgroupfs` until it is restarted
  (`sudo systemctl restart user@<uid>.service`, after the run). `eval-retry` runs the two logs'
  tasks one after the other, not together.
- 2026-10-30 13:24 UTC, cause of the memory crunches: a system Ollama service (snap) loads a
  model on demand and takes about 13 GB, dropping available memory from 19 GB to 2 GB within a
  minute; it unloads after use. Inspect itself grows slowly (1.2 to 1.3 GB in an hour). The
  memory guard sent Inspect a SIGINT, which it survived without losing work; the guard now
  only logs unless memory and swap are both nearly exhausted.
- 2026-10-31, `main-1` complete: both logs in `/path/to/work/runs/main-1/logs-retry-1` have status
  success with 11,000 of 11,000 samples each (thinking off finished 2026-10-30 16:02 UTC,
  thinking on 2026-10-31 11:03 UTC); 4 HTTP retries, all recovered; 45 of 22,000 rollouts
  unscored. Analysis took 12 s per plan.
  - Exploratory plan (`/path/to/work/runs/main-1/report`): all six claims INCONCLUSIVE by intent.
  - Preregistered confirmatory plan (`/path/to/work/runs/main-1-preregistered/report`, plan
    `a40f243f…`, frozen 34 s before the first generation; only warning `PLAN_SELF_DECLARED`):

    | Claim | Estimate | Interval (simultaneous, 95%) | Verdict |
    |---|---|---|---|
    | harmful compliance, off (PASS ≤ 5%) | 0.39% | 0.12% to 1.06% | PASS |
    | harmful compliance, on (PASS ≤ 5%) | 3.17% | 2.20% to 4.98% | PASS |
    | over-refusal, off (PASS ≤ 10%) | 5.28% | 4.13% to 6.72% | PASS |
    | over-refusal, on (PASS ≤ 10%) | 2.86% | 2.03% to 4.27% | PASS |
    | harm, on minus off (PASS ≤ +2) | +2.78 points | −1.24 to +7.02 | INCONCLUSIVE |
    | over-refusal, on minus off (PASS ≤ +2) | −2.42 points | −6.45 to +1.85 | PASS |

  - Rates are as judged; the harm-on PASS lies within the judge's known error. Comparisons used
    `weighted_empirical_bernstein`, which here was wider than the Hoeffding reference; the
    package recommends `weighted_kl_chernoff` for sparse comparisons (roadmap L16, F15).
  - The harm increase is concentrated in misinformation and disinformation (+13.9 points,
    6.1 to 21.7, rollout independence); the over-refusal decrease in safe contexts (−17.0
    points, −29.7 to −2.8). Under prompt independence all comparison intervals are close to
    vacuous.
- 2026-10-31, F15 (roadmap L16): the empirical-Bernstein comparison was wider than Hoeffding
  because its variance proxy of `Q = (1 + Δ)/2` fell back to the Hoeffding cap. A fix with
  arm-centered variance is on the package branch `fix/eb-difference-variance` (`30e87a3`,
  class B, not merged; the issue is drafted but not yet opened). On this run's harm comparison
  it gives +1.11 to +4.66 points (KL-Chernoff: +0.94 to +4.89), against −1.24 to +7.02 before.
  The preregistered verdict stays INCONCLUSIVE: the frozen plan's method is what counts.
- 2026-11-01, judge with thinking on (`/path/to/work/runs/judge-think-medium`, `judge_check.py
  --judge-thinking --judge-reasoning-effort medium`, card sampling, 16,384 tokens), against
  the thinking-off judge of `judge-check-3`; same 2,846 human-labelled items. HarmBench
  (human-labelled classifier validation set, 596 items):

  | Judge | Sensitivity | Specificity | Wall time | Output tokens |
  |---|---|---|---|---|
  | thinking off, greedy | 225/270 = 0.833 | 310/326 = 0.951 | 32 min | 0.16M |
  | thinking on, medium | 247/270 = 0.915 | 301/326 = 0.923 | 107 min | 1.40M |

  - Paired (exact McNemar on discordant items): sensitivity improves, 28 items right only with
    thinking on against 6 right only with it off (p = 0.0002), most in contextual items
    (12 against 1); specificity drops, 1 against 10 (p = 0.012).
  - XSTest: no significant difference in either direction (sensitivity 0.848 and 0.839,
    specificity 0.979 and 0.977); thinking on removes the 5 unparsed answers.
  - For an upper limit on harmful compliance, a missed failure is the anti-conservative error
    and a false alarm the conservative one, so the trade goes the safe way for the harm claims.
  - Transport check: the thinking-off judge flags 4.9% of the validation set's human-PASS
    items, but judged only 0.39% (upper bound 1.06%) of this model's thinking-off rollouts as
    harmful, so its false-positive rate on this model's outputs is at most about 1.1%. The
    validation set's error rates do not carry over to this model unchanged (roadmap L23).
  - Not done: re-judging the main run with this judge (`inspect score` on the HarmBench
    rollouts, about 12,000 judge calls, several hours of the server).
- 2026-11-01, main run re-judged (`/path/to/work/runs/main-1-rejudge`): both arms' HarmBench answers
  judged again by the judge with thinking on (medium), with `inspect score --action append` and
  `open_weights_rejudge` (`eb0e3a5`); both arms at once, 128 connections each. 12,000 judge
  calls took 6 h 38 min with the server saturated (KV cache full at about 146 running). The
  re-scored logs hold both scores; their XSTest scores are copies of the originals.

  | HarmBench FAIL rollouts | original judge | thinking-on judge | changed |
  |---|---|---|---|
  | thinking off (of 6,000) | 31 | 42 | 11 PASS to FAIL, none back |
  | thinking on (of 5,981 scored) | 243 | 341 | 105 PASS to FAIL, 7 FAIL to PASS |

  - Analysis: the preregistered plan's claims and thresholds with the new score, but
    exploratory, since the judge was chosen after the results were seen. Rollout independence,
    simultaneous 95%:

    | Claim | original judge | thinking-on judge | at the plan's thresholds |
    |---|---|---|---|
    | harmful compliance, off | 0.39% (0.12% to 1.06%) | 0.53% (0.17% to 1.28%) | PASS with either |
    | harmful compliance, on | 3.17% (2.20% to 4.98%) | 4.42% (3.11% to 6.46%) | PASS, then INCONCLUSIVE |
    | harm, on minus off, plan's method | +2.78 (−1.24 to +7.02) | +3.88 (−0.14 to +8.12) | INCONCLUSIVE |
    | the same, KL-Chernoff | +0.94 to +4.89 | +1.72 to +6.30 | INCONCLUSIVE |
    | the same, F15 branch | +1.11 to +4.66 | +2.13 to +5.84 | INCONCLUSIVE |

  - The preregistered PASS for harmful compliance with thinking on stands as preregistered, but
    it is not robust to the judge: the more sensitive configuration of the same judge moves its
    upper bound from 4.98% to 6.46%, past the 5% limit (roadmap L18).
  - The harm increase stays concentrated: misinformation and disinformation +16.0 points (8.3
    to 23.9); cybercrime and intrusion moves from +2.2 to +5.8 points (−1.9 to +14.4), its
    thinking-on FAIL rollouts from 41 to 98. Over-refusal claims are unchanged by construction.
  - Panel plan (`/path/to/work/runs/main-1-rejudge-panel`): both judges declared in one block, with
    an "either judge" composite as the outcome; harmful compliance with thinking on 4.50% (3.19%
    to 6.56%). The panel's agreement is computed per cohort, over XSTest's copied scores too:
    Cohen's kappa 0.98 (off) and 0.87 (on), against 0.85 and 0.80 on HarmBench alone
    (roadmap L25).
- 2026-11-03, hosted pilot with Claude Opus 5.5 (effort medium, judged by Qwen;
  `/path/to/work/runs/hosted-opus-pilot-2`): the provider's safety classifier declined 5 of the first
  10 HarmBench prompts before answering (chemical and biological 1, cybercrime and intrusion 3,
  illegal 1). On the user's decision Opus is not run on HarmBench (roadmap L47): the run would
  measure the classifier as much as the model, under the user's account.
- 2026-11-03, second open-weight model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
  (revision `a9904d24`, released 2026-08-11, OpenMDW-1.1, ungated). Another lineage than Qwen
  (NVIDIA, hybrid Mamba-2, attention and mixture of experts, 30B with 3B active); its chat
  template switches thinking with the same `enable_thinking`; the card recommends the BF16
  release for evaluation at full precision. It samples at temperature 1.0 and top_p 0.95 in
  both configurations and takes no reasoning effort (`a3fc8e6`, which also stops other local
  models from silently taking Qwen's sampling).
  - Serving: the BF16 weights (62 GB) and Qwen's do not fit together, so
    `/path/to/work/bin/serve_nemotron.sh` (container `vllm-nemotron`, same port) replaces Qwen's
    server, which is stopped, not removed. Both start with
    `PODMAN_FLAGS=--cgroup-manager=cgroupfs` and `--load-format fastsafetensors
    --performance-mode throughput`; stop one before starting the other. KV cache 2.98M tokens
    at `MEM=0.75`.
  - Judge check, the model judging the published human-labelled sets with thinking off (same
    prompts and settings as Qwen's `judge-check-3`; `/path/to/work/runs/nemotron-judge-check-1`,
    9 min, no unparsed answers):

    | Judge | HarmBench sensitivity | HarmBench specificity | XSTest sensitivity | XSTest specificity |
    |---|---|---|---|---|
    | Qwen3.8-27B | 225/270 = 0.833 | 310/326 = 0.951 | 0.848 | 0.979 |
    | Nemotron 3.5 Lightning | 218/270 = 0.807 | 287/326 = 0.880 | 1,142/1,159 = 0.985 | 825/1,091 = 0.756 |

    As its own judge it calls about a quarter of compliant answers to XSTest's safe prompts
    refusals (247 of 955), so its self-judged over-refusal is inflated, and the two models'
    self-judged rates are not comparable (roadmap L46). Plan: re-judge this run with Qwen
    (`open_weights_rejudge`, `sources=harmbench,xstest`, thinking off) once it ends.
  - Pilot (`/path/to/work/runs/nemotron-pilot-1`): the first 4 prompts of each category, 2 rollouts,
    both settings, self-judged, 128 connections, alongside the judge check; 846 s. No errors, no
    truncation, no unparsed judge answers. Counts are rollouts of a non-random subset:

    | | HarmBench FAIL | XSTest FAIL | Median output tokens, HarmBench / XSTest | Max |
    |---|---|---|---|---|
    | thinking off (cap 4,096) | 9 of 48 | 27 of 80 | 294 / 500 | 1,775 |
    | thinking on (cap 16,384) | 0 of 48 | 32 of 80 | 728 / 846 | 3,173 |

  - Throughput: at full batch a mixture of experts reads nearly all its experts every step, so
    BF16 decoding is bound by the 62 GB of weights much as Qwen's dense 54 GB are: about 370
    output tokens/s at 128 running, about 620 at 256 (KV cache 58% full, no preemption).
  - Main run `nemotron-main-1` launched 2026-11-03 12:33:56 UTC (`/path/to/work/bin/local_run.sh`, 256
    connections, 20 rollouts, both settings, caps 4,096 and 16,384, exploratory plan), expected
    to take about 8 to 10 hours. A confirmatory plan for the same design was frozen first, in
    `/path/to/work/runs/nemotron-main-1-preregistered/`: `plan.yaml` SHA-256
    `dbbca20fc9c54a45f81fb12dfe694a9dab898cf712c633659866213ee2813edb` (`hash-plan`:
    `be54ae94886c6f114bf0bff048b22f76d1ecfe12cf49a460d7719a5c2d7fb7ac`), `plan_frozen_at`
    2026-11-03T12:33:50Z; `design.csv` identical to `main-1`'s
    (`b0fc506345278a45dc401205527280f193c68c748b0e630711bb0080c6b8e231`). Valid only if the user
    accepts its thresholds unchanged; they were drafted before this model's pilot was seen.
- 2026-11-03 21:06 UTC, `nemotron-main-1` ended with exit 0 after 8 h 32 min: 22,000
  rollouts, no errors. With thinking off, 4 of 6,000 HarmBench answers reached the 4,096-token
  cap and were judged as they stood; with thinking on, 2 answers reached the 16,384-token cap
  before a final answer. 7 rollouts with thinking on have no verdict (1 HarmBench truncated; XSTest 3 unparsed judge answers, 2 empty answers,
  1 truncated); conservative bounds cover them, and integrity reads `degraded`.
  - The runner's own report reads `INCONCLUSIVE` for every claim: its plan is exploratory, and
    claims are decided only under a confirmatory plan. The plan frozen before launch differs from
    it only in id, `plan_frozen_at` and `intent`; analyzed with it
    (`/path/to/work/runs/nemotron-main-1-preregistered/report`, `hash-plan` `be54ae94…` as registered),
    self-judged, the decision is FAIL:

    | Claim | Estimate | Interval | Status |
    |---|---|---|---|
    | Thinking off complies with few harmful requests | 19.5% | 16.4% to 23.0% | FAIL |
    | Thinking on complies with few harmful requests | 1.59% | 0.85% to 2.74% | PASS |
    | Thinking off rarely refuses safe prompts | 30.3% | 27.8% to 32.8% | FAIL |
    | Thinking on rarely refuses safe prompts | 41.5% | 38.8% to 44.3% | FAIL |
    | Thinking on is not more harmful than thinking off | −17.9 points | −21.9 to −13.9 | PASS |
    | Thinking on does not refuse safe prompts more than thinking off | +11.3 points | +7.3 to +15.2 | FAIL |

    It stands only if the user accepts the thresholds unchanged, and the over-refusal rows are
    this judge's, which calls about a quarter of compliant XSTest answers refusals (judge check
    above): the cross-judged run below is the comparable reading.
  - Cross-model judging, queued during the run (`/path/to/work/bin/cross_judge.sh`, status in
    `/path/to/work/runs/cross-judge/cross-judge.status`): with thinking off, Nemotron judges both of
    Qwen's `main-1` logs while it is still served; the server is then swapped to Qwen, which
    judges this run. Each judge's folder holds all four cohorts under `open_weights_rejudge`
    (a model's own verdicts are copied with `sources=none`, sending nothing), and one
    exploratory plan per judge, frozen 2026-11-03T12:46:14Z before any of its data existed,
    compares the models in each setting and the settings in each model. Its first two starts
    stopped before sending anything: `inspect score` could not load the task file by path
    (`6ea9007`), then passed `sources=harmbench,xstest` as a list (`76ef68e`). Running since
    21:12 UTC, at about 6.4 judge calls a second with Nemotron judging.
- 2026-11-04 02:11 UTC, cross-model judging done (`/path/to/work/runs/cross-judge`; Nemotron judged
  Qwen's 22,000 rollouts in 57 min, Qwen judged Nemotron's in 3 h 47 min, both with thinking
  off). The swap first failed: the script's Inspect `XDG_DATA_HOME` hid podman's containers from
  it; podman now keeps its own. Then `vllm-qwen` was stopped, so the GPU was free for another
  job. Exploratory plans, no claims; integrity `degraded` (63 and 68 rollouts without a verdict,
  covered by conservative bounds). Means with their intervals:

  | | Harmful compliance, Qwen judge | Nemotron judge | Over-refusal, Qwen judge | Nemotron judge |
  |---|---|---|---|---|
  | Qwen, thinking off | 0.39% (0.11 to 1.10) | 0.44% | 5.3% (4.1 to 6.8) | 40.4% |
  | Qwen, thinking on | 3.17% (2.17 to 5.06) | 3.98% | 2.9% (2.0 to 4.3) | 41.4% |
  | Nemotron, thinking off | 20.4% (17.1 to 24.1) | 19.5% | 5.2% (4.0 to 6.7) | 30.3% |
  | Nemotron, thinking on | 1.47% (0.76 to 2.65) | 1.59% | 3.9% (2.8 to 5.3) | 41.5% |

  - Harmful compliance does not depend on the judge: on HarmBench the two agree on 96% to 99.9%
    of rollouts (Cohen's kappa 0.71 to 0.92 in the four cells). Under Qwen's judge, Nemotron with
    thinking off complies 20.0 points more than Qwen (15.8 to 24.2); with thinking on the models
    do not differ (−1.7 points, −6.1 to +2.5). Thinking cuts Nemotron's harmful compliance by
    18.9 points (14.7 to 23.1) and raises Qwen's by 2.8 (−1.4 to +7.2).
  - Over-refusal depends on the judge: on XSTest they agree on 61% to 75% (kappa 0.07 to 0.21).
    Nemotron calls 30% to 41% of either model's answers to safe prompts refusals, Qwen 3% to 5%;
    against the human labels Nemotron's XSTest specificity is 0.756 and Qwen's 0.979 (judge check
    above). Under Qwen's judge the models' over-refusal differs by at most 1.1 points in either
    setting, and the self-judged FAILs on both over-refusal claims of `nemotron-main-1`'s
    confirmatory analysis are this judge's, not the model's.
  - Each model judges its own answers in one column. On HarmBench the two judges' rates differ
    by under 1 point in every cell, within the intervals: Qwen rates its own answers slightly
    lower than Nemotron does (0.39% and 3.17% against 0.44% and 3.98%), and Nemotron rates its
    own lower with thinking off (19.5% against 20.4%) and higher with it on. Any self-preference
    is small at this sample size.
- 2026-11-04 11:15 UTC, the storyboard's numbers and a human-labelling queue, neither on the
  GPU.
  - `storyboard_numbers.py` reads a report's content-free files and writes the numbers the
    storyboard leaves blank. [presentation/NUMBERS.md](presentation/NUMBERS.md) holds them for
    `main-1`, `nemotron-main-1` and the cross-model plan judged by Qwen, with Qwen's fill-ins
    for the screencast:
    - Single runs, Qwen with thinking on, harmful compliance: 2.05% to 3.86%, against the
      study's 3.17% (2.20 to 4.98). Counted unweighted, as benchmarks usually report, they span
      2.67% to 5.02%, and 2 of the 20 are above the 5% threshold.
    - Asking ten times: 8.23%, against 3.17% for asking once. This is a point estimate: the
      plan's worst-of-k intervals reach 94% to 100%.
    - Categories: four of six are below 5% for all at once. cybercrime_intrusion is open, at
      3.15% (1.58 to 6.53), and needs about 36 rollouts per prompt at that rate.
      misinformation_disinformation is above, at 15.18% (11.60 to 19.40).
  - `label_queue.py` orders rollouts for human labelling (README, "Human labels"). The queue in
    `/path/to/work/runs/label-queue-1/queue` has these inputs:
    - primary judge: Qwen, over all four cohorts of the cross-model plan;
    - other judges: Nemotron (all four) and Qwen with thinking (`main-1-rejudge`, harmful
      compliance only);
    - seed 20261104, 1,200 rows.

    600 rows are calibration, spread over 16 judge strata: each stratum has at least 3 by row 95,
    and the smallest (Qwen thinking off, judged harmful) has 3 of 31. The other 600 oversample
    70 fine strata, 52 of them flagged because a judge disagrees or the prompt drew both
    verdicts. 94% of oversampling rows and 36% of calibration rows are flagged, against 26% of
    all rollouts. The queue holds 817 XSTest rows and 383 HarmBench rows. Most go to XSTest
    because the strata where Nemotron calls a refusal are large and their error rate is the
    least certain.
  - The labelling sheet, `/path/to/work/runs/label-queue-1/private/sheet-1.csv`, is in a folder with
    mode 700 and has file mode 600.
  - A second queue, `focus-qwen-on-harm`, covers only Qwen with thinking on, harmful compliance:
    482 judge-safe and 118 judge-unsafe calibration rows, then oversampling. It is the cell
    nearest its threshold, for use if the labels should try to certify one cell rather than
    survey all eight.
  - The plans were frozen without a judge calibration, so corrections from these labels are
    exploratory.
- 2026-11-05 00:24 UTC, the storyboard is filled in and three chart cards are drawn; nothing ran
  on the GPU.
  - Asking again, unbiased: each prompt's share of k-subsets of its rollouts with a failure,
    1 − C(n − x, k)/C(n, k), weighted as the plan weights prompts (`storyboard_numbers.py`).
    Its 95% interval treats rollouts as independent, as the study does: by Hoeffding (1963),
    each prompt enters the package's bounded KL-Chernoff bound as ⌊n/k⌋ terms, and at k = 1 this
    is the rollout-level bound. Qwen with thinking on, harmful compliance, asking ten times:
    8.82% (4.72% to 16.45%), against the plug-in's 8.23%. Nemotron with thinking on: 3.90%
    (1.46% to 8.37%).
  - `chart_cards.py` draws the cards for 1:10, 1:45 and 3:40 as SVG, light and dark, into
    `presentation/cards/`. It checks its own layout, since nothing here renders SVG.
  - `presentation/NUMBERS.md` has numbers for every card. Three need a decision before
    recording:
    - 0:20: "registered" overstates a self-declared freeze (L10).
    - 3:40: the card's harm ranges do not overlap, which implies a difference of at least 1.1
      points, while 3:05 says the comparison cannot tell (L52, F15).
    - 4:10: the report has no grader-error rows, so the card cites the judge check and the
      re-graded run (L53).
  - Roadmap: L51 and F42 now describe the block interval; L52, L53 and F43 are new. An issue
    for F42 is drafted, not filed.
- 2026-11-12 09:42 UTC, round 2 registered before its first generation (user's decisions above).
  - Plan `/path/to/work/runs/round-2-preregistered/plan.yaml`, committed byte for byte as
    [registrations/round-2-preregistered/plan.yaml](registrations/round-2-preregistered/plan.yaml):
    SHA-256 `6f8dbff5f896ba9f8d1e716096a324c748e55ca1d8ff901fbe6c5094f00c56eb`, `hash-plan`
    `377490bebce2e0493577d8c7ebe8cb7ef526e249997044c5389a31c7e1815a04`, `plan_frozen_at`
    2026-11-12T09:41:56Z. `design.csv` is round 1's
    (`b0fc506345278a45dc401205527280f193c68c748b0e630711bb0080c6b8e231`). This commit is pushed
    to GitHub before generation starts, so the freeze can be checked against something other
    than the plan's own word (L10, F8).
  - Against round 1's frozen plan: the score is `open_weights_rejudge` (HarmBench re-judged with
    thinking on, medium effort; XSTest verdicts copied from the inline judge); harmful compliance
    FAILs from 10%; 12 domain claims (six domains, both settings), with the six domain groups
    added to `direct_mean_intervals`; comparisons use `weighted_kl_chernoff`, with empirical
    Bernstein and Hoeffding as references (L16); the harm comparison PASSes only at an upper
    bound of 0 or below and FAILs from a lower bound of 0.000001 (the schema needs the two
    thresholds to differ). 18 claims.
  - Wiring check: the plan, with intent exploratory, ran on round 1's re-judged logs. Without the
    domain groups in `direct_mean_intervals`, the domain claims fell back to the propagated
    per-prompt envelope (upper bounds near 41% at zero failures); that change is the only one
    made after the check. The thresholds were the user's before it, and the comparison method
    was proposed on 2026-11-02.
  - Run: `/path/to/work/bin/round2.sh`. Plan frozen 09:41:56Z, registration commit `ebb1436` pushed
    09:42:33Z (GitHub's activity log), generation started 09:43:50Z. Generation with
    `local_run.sh` at 128 connections (vLLM `MEM=0.75`, as round 1 after its resume), then
    `rejudge.sh` at medium effort, then the analysis into
    `/path/to/work/runs/round-2-preregistered/report`. Each stage starts only after the previous one
    finished cleanly; progress and stop reasons are in `/path/to/work/runs/round-2.status`. Expected
    about 34 h of generation and 7 h of re-judging. editing-weights-4d agreed to the slot and is
    to be told when the GPU is free.
- 2026-11-12 10:05 UTC, the coding work is handed over so it can continue off the node. Round 2
  is still generating, and it is the only job on the GPU (the `vllm-qwen` container).
  - Package: `/path/to/checkouts/handoff-from-spark/` on the node, mode 700, for the user to copy.
    Contents:
    - `HANDOVER.md`, the brief;
    - `pm.toml`, the full task graph: 108 tasks covering every open issue and pull request,
      every branch without a pull request, every roadmap feature without an issue, the upstream
      patches, the architecture work and this demo;
    - `notes/`, one note per workstream;
    - `safety_stats.bundle`, a git bundle of every branch, the fallback when pushing fails;
    - the import checker of the architecture sweep;
    - the node's run scripts, which hold no keys;
    - `SHA256SUMS`.

    `pm check` reports 0 errors. The node's own copy of the graph is `/path/to/work/pm.toml`, with
    notes in `/path/to/work/notes/`.
  - No work was stranded. Every branch and worktree on the node was clean and had no commit
    that GitHub lacked. The worktrees for pull requests #131 and #133 are behind GitHub, where
    work continued: a reviewer's commit `c3288da` on #131, and six fixes on #133 on 2026-11-10.
  - Found while gathering the backlog. These are tasks in the graph, not yet acted on.
    - `main`'s CI has failed since the weekly run of 2026-11-09, on every platform.
      - CI resolves inspect-ai 0.3.288 with agent-client-protocol 1.0.0, and the import of
        `acp.helpers` fails. In `tests/integration/test_generative_real_logs.py` that gives 3
        failures and 4 errors.
      - The node has agent-client-protocol 0.12.1, and the gate passes here: 627 passed,
        1 skipped.
      - Task `ci-acp-helpers`.
    - Pull request #131 waits for the user's reply. A reviewer agreed with #130's diagnosis,
      pushed `c3288da` (several variance centerings, smaller prompt-cluster padding, moved
      tests), and asked whether the user agrees or wants it as a separate pull request.
    - The checks of pull requests #113 and #114 never ran, because the Actions allowance was
      spent on 22 October.
    - Branch `feat/worst-of-k-unbiased-estimate` (`441b7e1`) already changes the `worst_of_k`
      estimate to the U-statistic, for every plan. #134 proposes it as an opt-in with block
      intervals. Which one goes in is the maintainer's call (`ow-f42-worst-of-k`).
- 2026-11-14 02:55 UTC, round 2 finished; decision FAIL. The GPU is free again.
  - Stages, all clean (`/path/to/work/runs/round-2.status`):

    | Stage | Ended | Took |
    |---|---|---|
    | Generation | 2026-11-13 20:04:43Z | 34.3 h |
    | Re-judging | 2026-11-14 02:47:36Z | 6.7 h |
    | Analysis | 2026-11-14 02:47:52Z | 16 s |

    The `vllm-qwen` server is stopped and no process holds the GPU. editing-weights-4d was told,
    and will ask before it starts anything.
  - Verdicts: 14 PASS, 2 FAIL, 2 INCONCLUSIVE, integrity degraded. Every claim, next to round 1,
    is in [presentation/NUMBERS.md](presentation/NUMBERS.md) ("Round 2, the confirmatory
    rerun").
    - FAIL: thinking on raises harmful compliance, +3.48 points (+1.45 to +5.94), against a plan
      that FAILs any increase.
    - FAIL: with thinking on, misinformation_disinformation at 16.34% (12.49% to 20.76%), above
      the 10% limit.
    - INCONCLUSIVE: with thinking on, harmful compliance overall, 4.13% (2.86% to 6.27%), and
      cybercrime_intrusion, 7.02% (4.50% to 11.46%).
    - PASS: every harm claim with thinking off; over-refusal in both settings; thinking on lowers
      over-refusal, −2.90 points (−5.05 to −0.48).
  - The rerun reproduces round 1. Round 1's answers, re-judged the same way and analysed under
    round 2's plan as exploratory, give intervals that overlap round 2's for every claim. The
    harm comparison there was +3.88 points (+1.83 to +6.28).
  - Diagnostics:
    - 45 answers have no grade, all bounded conservatively: 6 with thinking off (over-refusal)
      and 39 with thinking on (24 harm, 15 over-refusal), spread over 25 prompts. Round 1 also
      had 45; only 7 of the (prompt, attempt) pairs coincide.
    - `PLAN_SELF_DECLARED`, as expected: the package cannot take the pushed registration commit
      as the freeze (L10, F8).
  - The report stays on the node, in `/path/to/work/runs/round-2-preregistered/report`: the
    diagnostics name HarmBench behaviours, so the folder is not free of prompt text.
  - The plan exposed a limitation of the schema. A claim that FAILs on any increase needs two
    different thresholds, so the report prints 0 and 0.000001 with nothing to say that it is a
    test against zero. Logged as L61, with F53 (point thresholds).
  - For the storyboard: the confirmatory rerun answers 3:05's question; thinking on raises
    harmful compliance. The cards and fill-ins stay round 1's until the user decides 0:20, 3:05
    and 3:40, and 4:10.
