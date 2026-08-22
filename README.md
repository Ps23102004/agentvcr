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
python3 -m agentvcr shadow cassette.json --model gemma4:e4b-mlx --limit 25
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

$ python3 -m agentvcr shadow real_cassette.json --model gemma4:e4b-mlx --limit 25
model: gemma4:e4b-mlx  steps scored: 25
exact tool-name match: 12.0%
argument similarity:   11.6%
first divergence at step: 2
```

**Headline: recorded a real 1,218-tool-call, 3,933-step session into a 2.6 MB cassette (from a 46 MB transcript); replayed it offline in ~0.01s (under a hundredth of a second, repeat runs measured 0.009s-0.011s) for $0.00. gemma4:e4b-mlx (a local 4B model) picked the same next tool as claude-sonnet-5/claude-fable-5 on 12.0% of the first 25 (of 1,218) tool-calling steps, first diverging at step 2.**

This is a deliberately bounded, un-extrapolated sample — 25 local-model calls at ~10-20s each is what fits in a few minutes on this machine. It is not a claim about the other 1,193 steps. The honest headline is "12.0% on 25 real steps," not a guess at what a full run would show.

Tool-name confusion (recorded → predicted), top entries from that same 25-step sample:

```
Bash -> mcp__claude_ai_Gmail__search_threads    x12
Bash -> AskUserQuestion                         x7
Bash -> Bash                                    x3
Bash -> mcp__web-search-prime__web_search_prime x2
Bash -> mcp__claude-ai_Gmail__search_threads    x1
```

All 25 recorded "actual" tool calls in this sample happened to be `Bash` (it's the most common tool in the session, 462 of 1,218 calls) — so this sample specifically measures "does a 4B local model recognize a Bash moment," and mostly it guesses a different tool (often a Gmail/search MCP call) instead. That's a real, useful, unflattering data point about the small model, not cherry-picked.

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
- **shadow**: at each recorded assistant step that called a tool, it feeds a local Ollama model (`gemma4:e4b-mlx` by default, via `POST /api/generate`, stdlib `urllib.request` only) the conversation prefix and the set of tool names seen in the cassette, and asks which tool it would call next. Compares the model's answer to what was actually recorded: exact tool-name match %, `difflib`-based argument similarity %, index of first divergence, and a confusion table of (recorded → predicted) tool pairs.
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
