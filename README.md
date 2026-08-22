# agentvcr

VCR cassettes for agent runs: record a real agent session once, then replay it deterministically — offline, for free — to regression-test your harness, or check whether a cheaper model picks the same next tool given a truncated text-only summary of what happened so far.

## The problem

Every agent harness change risks silently breaking the trajectory the agent takes — which tool it calls, in what order, with what arguments — and the only way to check today is to burn real API calls against a live model. There's no `vcrpy` for agent runs: no portable, harness-agnostic recording of "here's exactly what happened" that you can replay for $0 or feed to a cheaper model to see if it agrees. agentvcr is that recording: point it at a Claude Code transcript, get back a small JSON cassette, and test against it forever without spending another token on the recorded part.

## Install

```
git clone <this repo>
cd agentvcr
python3 -m agentvcr --help
```

No dependencies. Python 3.9+, stdlib only.

## Use

```
python3 -m agentvcr record --from ~/.claude/projects/<slug>/<uuid>.jsonl -o cassette.json
python3 -m agentvcr replay cassette.json
python3 -m agentvcr shadow cassette.json --model gemma4:e2b-mlx --sample 150
python3 -m agentvcr diff cassette_a.json cassette_b.json
python3 -m agentvcr serve cassette.json --port 8787
```

## What it found

Real run against a real Claude Code transcript (`31b6ec59-3405-458c-8181-b213fc881610.jsonl`, 46 MB, 2,304 claude-sonnet-5 + 188 claude-fable-5 messages):

```
$ python3 -m agentvcr record --from 31b6ec59-....jsonl -o real_cassette.json
recorded 3933 steps -> real_cassette.json
# 46 MB transcript -> 2.6 MB cassette (17.6x smaller), 0.25s

$ python3 -m agentvcr replay real_cassette.json --quiet
replayed 3933 steps in 0.009s for $0.00
tool calls: 1218  orphan tool_results: 0  unresolved tool_use: 0  out-of-order timestamps: 7
OK: every tool_result matches a prior tool_use

$ python3 -m agentvcr shadow real_cassette.json --model gemma4:e2b-mlx --sample 150
model: gemma4:e2b-mlx  sample: 150 steps (systematic, num_predict=65)
recorded tool distribution in sample: {'Bash': 51, 'mcp__claude-in-chrome__computer': 35, 'TaskUpdate': 9, 'Edit': 8, 'ScheduleWakeup': 7, 'mcp__claude-in-chrome__navigate': 6, 'Write': 5, 'mcp__web-search-prime__web_search_prime': 4}
match: 34.7%  wrong: 65.3%  unparseable: 0.0%  (these three sum to 100%)
match rate over parseable responses only: 34.7%
95% CI on match rate (n=150, iid approximation): 27.5%-42.6%
argument similarity (matched-tool steps only, n=52): 15.3%
first divergence at step: 2
```

**Headline: recorded a real 1,218-tool-call, 3,933-step session into a 2.6 MB cassette (from a 46 MB transcript); replayed it offline in ~0.01s (repeat runs measured 0.009s-0.011s) for $0.00. gemma4:e2b-mlx (a local 2B model), given a truncated text-only prefix and the tools seen so far (not the whole session's tool list), picked the same next tool as claude-sonnet-5/claude-fable-5 on 34.7% of a 150-step sample spread systematically across the whole session (12.3% of the 1,218 tool-calling steps) — 95% CI 27.5%-42.6%, first diverging at step 2. Every one of the 150 responses was parseable (0% unparseable) once `num_predict` was sized to actually fit the longest tool name instead of truncating it.**

Full result, including every field below, is committed at [`results/shadow-gemma4-e2b-mlx-2026-08-21.json`](results/shadow-gemma4-e2b-mlx-2026-08-21.json) so this number is auditable without re-running against an unpinned local model.

**Three numbers, not one, and why:** an earlier draft of this README reported a single "26.7% match" figure from a `num_predict=16` run and called the leftover 17.3% "unparseable" without saying that unparseable responses were *also* being counted against the match rate's denominator — conflating "guessed wrong" with "gave no usable answer." This version reports match / wrong / unparseable as a strict 100%-summing partition, plus match-rate-over-parseable-only as the number that actually isolates model capability from output-budget artifacts. In this run they're the same number (34.7%) because raising `num_predict` from 16 to 65 (measured against this cassette's real longest tool name, `mcp__plugin_context7_context7__resolve-library-id`, 49 chars) eliminated unparseable responses entirely — they dropped from 26/150 (17.3%) to 0/150. That confirms the earlier 16-token cap was truncating long MCP tool names mid-string and scoring the truncation as a miss, not a genuine model failure.

The 150 steps are picked by **systematic sampling** — spread across the whole session by ordinal position (`--sample 150`, not `--limit`, which just takes the first N and, as an earlier draft of this README did, accidentally measured one degenerate slice: the first 25 tool calls in this transcript happen to be almost all `Bash`). Systematic sampling isn't random, and by construction it never lands on the list's final index — see Limitations. The recorded-tool distribution above shows the sample is a reasonable cross-section of the real session's tool mix (Bash 51, the Chrome computer tool 35, TaskUpdate 9, Edit 8, ScheduleWakeup 7, ... — 19 distinct tools total, full breakdown in the committed result file).

**A real perf finding about running this locally:** Ollama serializes requests on one model runner, and if the model isn't already resident, most of a call's latency is reload time, not inference — one clean benchmark on this machine showed `gemma4:e4b-mlx` at 2.95-4.70s/call with `eval_duration` (actual inference) at just 88ms of that. Run another local-model job at the same time and every request queues behind it — the same embedding call that normally takes 0.27s measured 25s under concurrent load from three sibling jobs, then dropped back to 0.47s once they cleared. This run's own wall-clock time isn't a clean latency number for that reason — the match/unparseable/confusion results above don't depend on speed, so they're unaffected. Practical takeaway: set `keep_alive` (agentvcr sets `"30m"`) so the model stays resident, and don't run two model-consuming jobs against the same Ollama server at once if you want representative timing.

Tool-name confusion (recorded → predicted), top entries from the 150-step sample:

```
Bash -> Bash                                                      x25
mcp__claude-in-chrome__computer -> mcp__claude-in-chrome__computer x11
Bash -> Write                                                     x10
mcp__claude-in-chrome__computer -> AskUserQuestion                x9
mcp__claude-in-chrome__computer -> Write                          x6
Edit -> Write                                                     x6
ScheduleWakeup -> Bash                                             x5
Bash -> ExitPlanMode                                              x5
mcp__claude-in-chrome__navigate -> mcp__claude-in-chrome__navigate x4
TaskCreate -> TaskCreate                                          x3
```

A 2B local model gets `Bash` right about half the time it's actually `Bash` (25/51 in this sample) and gets `mcp__claude-in-chrome__computer` right about a third of the time (11/35) — much better than the earlier, truncation-distorted run suggested. Its most common failure mode is guessing `Write` when the real call was something else (`Bash`, `Edit`, or the Chrome computer tool). That's a real, unflattering, honest number for this model on this session, not a cherry-picked one.

The 7 "out-of-order timestamps" in the replay report aren't a bug in agentvcr — they're real: this transcript interleaves a sub-agent (sidechain) conversation into the same file, so a few timestamps appear slightly out of sequence relative to the parent thread. `replay` surfaces that instead of hiding it.

`diff` against a second, unrelated real session (`f45c3935-...jsonl`, 1,253 steps) confirms it does the obvious right thing — two unrelated conversations diverge immediately:

```
$ python3 -m agentvcr diff real_cassette.json other_cassette.json --json
steps: a=3933 b=1253  match ratio: 0.0197
first divergence: a[0] / b[0]
```

## How it works

- **record**: streams a `.jsonl` transcript line by line (`try/except json.loads`, malformed lines skipped), keeps only `type: user|assistant` lines, and turns each into a `step`: role, model, concatenated text, thinking length, tool calls (name + full input — these define the trajectory being tested), and tool *results*. Tool_result bodies are never copied into the cassette by default — only a sha256, a byte length, and a short preview. That's the point: tool outputs can be megabytes and can contain anything (file contents, API responses, secrets); the cassette stays small and safe to commit. Pass `--full` to also write full (redacted) bodies to a `_blobs/` sidecar directory next to the cassette.
- **redaction**: on by default, always. A regex pass over every string that lands in the cassette (text, tool call inputs, tool_result previews) scrubs `sk-...`, `ghp_.../gho_...`, `AKIA...`, `Bearer ...` tokens, and generic long hex/base64 blobs, replacing them with `[REDACTED:<label>]`. Disable with `--no-redact` if you really want raw secrets in your test fixtures (you don't).
- **replay**: walks the recorded steps and checks internal consistency — every `tool_result` id must match a `tool_use` id recorded earlier, ordering must be sane. No model is called, so it's instant and free; that's the harness regression test.
- **shadow**: at each recorded assistant step that called a tool, it feeds a local Ollama model (`gemma4:e2b-mlx` by default, via `POST /api/generate` with `think: false` and a `num_predict` sized to the cassette's longest real tool name, stdlib `urllib.request` only) a **truncated, text-only prefix** — every prior message capped to `PREFIX_MSG_CHARS` (200 chars) and the whole prefix capped to `PREFIX_TOTAL_CHARS` (2,000 chars); recorded `tool_result` bodies are never included — plus the tool names **seen strictly before that step** (not the full session's tool list — including later-introduced tools would leak the future). It asks which tool comes next and scores: exact match / wrong / unparseable rates (an exhaustive 3-way split, all three sum to 100%), a 95% Wilson confidence interval on the match rate, `difflib`-based argument similarity computed only over steps where the tool name matched (meaningless to average across mismatched tools, so it isn't), index of first divergence, and a confusion table. `--sample N` performs **systematic sampling**: N steps spread across the whole session by ordinal position (not random, and it structurally excludes the list's final index) — use this, not `--limit` (which just takes the first N), for a representative score.
- **diff**: aligns two cassettes' step signatures (`role:tool_names`) with `difflib.SequenceMatcher` and reports the first point of divergence and which tools differ.
- **serve**: a minimal `http.server` that binds to `127.0.0.1` only and answers `POST /v1/messages` by replaying the cassette's recorded assistant turns in order, shaped like a real Anthropic Messages API response (text + tool_use blocks, `stop_reason`, `usage`). No streaming — if your harness needs SSE streaming, this mock doesn't emulate it, only single-shot JSON responses.

## Limitations

- The `shadow` score measures **next-tool agreement given a truncated, text-only prefix**, not task success and not "would this model have behaved the same with full context." A model can pick the same tool for the wrong reason, pick a different-but-equally-valid tool and get scored as a "miss," or fail simply because the prefix (200 chars/message, 2,000 chars total, no tool_result bodies) left out the detail it needed. It's a fast, free proxy signal, not a substitute for actually running the cheaper model end to end.
- The reported 95% confidence interval treats the sampled steps as independent Bernoulli trials. They aren't: steps from one conversation are sequentially dependent (a `Bash` streak tends to follow a `Bash` streak), so the true uncertainty is very likely wider than a naive Wilson interval reports. Treat the interval as a floor on the uncertainty, not the whole story.
- A cassette is **not a full environment simulator**. It replays what one specific run recorded; it doesn't simulate a filesystem, a live API, or how tool outputs would change if the agent took a different path. `replay` and `serve` can only ever show you the one recorded trajectory, in order.
- Redaction is pattern-based (regex), not a secret scanner — it catches common key/token shapes, not everything. Treat cassettes as "safer to share," not "guaranteed secret-free."
- `serve` emulates the shape of the Messages API, not its semantics: no streaming, no real token counting, no validation of the request against tool schemas.

## Tests

```
python3 test_agentvcr.py
```

Builds a synthetic transcript, records it, replays it, and asserts: orphan `tool_result` detection fires on a planted bad id, secret redaction actually strips a planted `sk-` key and `ghp_` token, and `diff` finds a planted tool-call divergence. No network — the local-model call is monkeypatched.

---

Part of a five-tool agent-ops suite: [ctxlens](https://github.com/Ps23102004/ctxlens) · [squeeze](https://github.com/Ps23102004/squeeze) · [agentvcr](https://github.com/Ps23102004/agentvcr) · [memgc](https://github.com/Ps23102004/memgc) · [membench](https://github.com/Ps23102004/membench)
