# agentvcr

VCR cassettes for agent runs: record a real agent session once, then replay it deterministically — offline, for free — to regression-test your harness or check whether a cheaper model would have made the same tool calls.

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
model: gemma4:e2b-mlx  sample: 150 steps (evenly-spaced)
recorded tool distribution in sample: {'Bash': 51, 'mcp__claude-in-chrome__computer': 35, 'TaskUpdate': 9, 'Edit': 8, 'ScheduleWakeup': 7, 'mcp__claude-in-chrome__navigate': 6, 'Write': 5, 'mcp__web-search-prime__web_search_prime': 4}
exact tool-name match: 26.7%  (unparseable responses: 26/150)
argument similarity:   5.2%
first divergence at step: 2
```

**Headline: recorded a real 1,218-tool-call, 3,933-step session into a 2.6 MB cassette (from a 46 MB transcript); replayed it offline in ~0.01s (repeat runs measured 0.009s-0.011s) for $0.00. gemma4:e2b-mlx (a local 2B model) picked the same next tool as claude-sonnet-5/claude-fable-5 on 26.7% of a 150-step sample spread evenly across the whole session (12.3% of the 1,218 tool-calling steps), first diverging at step 2. 26 of those 150 responses (17.3%) were unparseable — no tool name at all, not a wrong guess — and are counted and reported separately from the wrong-guess rate.**

The 150 steps are **evenly spaced across the entire session** (`--sample 150`, not `--limit`, which would just take the first N and — as an earlier draft of this README did — accidentally measure one narrow, unrepresentative slice: the first 25 tool calls in this transcript happen to be almost all `Bash`). The recorded-tool distribution above shows the sample is a reasonable cross-section of the real session's tool mix (Bash 51, the Chrome computer tool 35, TaskUpdate 9, Edit 8, ScheduleWakeup 7, ... — 19 distinct tools total, full breakdown in `--json` output).

**A real perf finding about running this locally:** Ollama serializes requests on one model runner, and if the model isn't already resident, most of a call's latency is reload time, not inference — one clean benchmark on this machine showed `gemma4:e4b-mlx` at 2.95-4.70s/call with `eval_duration` (actual inference) at just 88ms of that. Run another local-model job at the same time and every request queues behind it — the same embedding call that normally takes 0.27s measured 25s under concurrent load from three sibling jobs, then dropped back to 0.47s once they cleared. This 150-step run itself very likely shared the machine with other local-model jobs, so its wall-clock time isn't a clean number — the match/unparseable/confusion results above are unaffected (they don't depend on speed), but don't read the run's duration as a latency benchmark. Practical takeaway: set `keep_alive` (agentvcr sets `"30m"`) so the model stays resident, and don't run two model-consuming jobs against the same Ollama server at once if you want representative timing.

Tool-name confusion (recorded → predicted), top entries from the 150-step sample:

```
Bash -> Bash                                      x25
mcp__claude-in-chrome__computer -> (unparseable)  x14
mcp__claude-in-chrome__computer -> AskUserQuestion x8
Bash -> Write                                     x8
Edit -> Write                                     x5
TaskUpdate -> Bash                                x5
mcp__claude-in-chrome__navigate -> (unparseable)  x4
mcp__claude-in-chrome__computer -> Agent          x4
TaskCreate -> TaskCreate                          x4
ScheduleWakeup -> Bash                            x4
```

A 2B local model gets `Bash` right about half the time it's actually `Bash` (25/51 in this sample), but the `mcp__claude-in-chrome__computer` tool — the session's second most common call — is where it struggles most: unparseable or wrong on all 35 occurrences. That's a real, unflattering, honest number for this model on this session, not a cherry-picked one.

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
- **shadow**: at each recorded assistant step that called a tool, it feeds a local Ollama model (`gemma4:e2b-mlx` by default, via `POST /api/generate` with `think: false` and a small `num_predict`, stdlib `urllib.request` only) the conversation prefix and the set of tool names seen in the cassette, and asks which tool it would call next. `--sample N` picks N steps evenly spread across the whole session (use this, not `--limit`, for a representative score — see below). Compares the model's answer to what was actually recorded: exact tool-name match %, `difflib`-based argument similarity %, an `unparseable` count (responses with no extractable tool name — kept separate from wrong guesses), index of first divergence, and a confusion table of (recorded → predicted) tool pairs.
- **diff**: aligns two cassettes' step signatures (`role:tool_names`) with `difflib.SequenceMatcher` and reports the first point of divergence and which tools differ.
- **serve**: a minimal `http.server` that binds to `127.0.0.1` only and answers `POST /v1/messages` by replaying the cassette's recorded assistant turns in order, shaped like a real Anthropic Messages API response (text + tool_use blocks, `stop_reason`, `usage`). No streaming — if your harness needs SSE streaming, this mock doesn't emulate it, only single-shot JSON responses.

## Limitations

- The `shadow` score measures **next-tool agreement**, not task success. A model can pick the same tool for the wrong reason, or pick a different-but-equally-valid tool and get scored as a "miss." It's a fast, free proxy signal, not a substitute for actually running the cheaper model end to end.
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
