"""Feed a local model a truncated text-only prefix at each step and see if it picks the
same next tool — next-tool agreement, not a claim that the model saw equivalent context
(see PREFIX_MSG_CHARS / PREFIX_TOTAL_CHARS below: no tool_result bodies enter the prompt).

Perf note: Ollama serializes requests on one model runner, and each call reloads the model
if it isn't already resident — so per-call latency is dominated by load time, not inference,
and running this alongside another local-model job makes every request look pathologically
slow (both are true whether or not the two jobs share a model). keep_alive below keeps the
model resident across this run's own calls; avoid running two model-consuming jobs at once
for anything close to the numbers in the README.
"""
import difflib
import json
import math
import urllib.error
import urllib.request
from collections import Counter

from .cassette import load_cassette

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e2b-mlx"
PREFIX_MSG_CHARS = 200  # each recorded message is truncated to this many chars in the prompt
PREFIX_TOTAL_CHARS = 2000  # the whole prefix (all messages) is capped to this many chars
# num_predict floor: measured against this repo's real 46 MB demo transcript, the longest
# tool name is `mcp__plugin_context7_context7__resolve-library-id` (49 chars) — num_predict=16
# truncated it mid-name every time (silently inflating the unparseable rate with an artifact
# of this setting, not the model's actual capability); 48 reliably completes it plus a short
# input. Actual value used is sized per-cassette from its real tool names, floor 48.
MIN_NUM_PREDICT = 48


def ollama_generate(model, prompt, host=OLLAMA_HOST, timeout=60, num_predict=MIN_NUM_PREDICT):
    """POST to /api/generate. Returns the response text, or None if Ollama is unreachable.

    think=False matters: without it, thinking-capable small models burn their entire
    num_predict budget on hidden reasoning and return an empty string, which would silently
    get scored as a wrong answer instead of what it actually is (no answer at all).
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"num_predict": num_predict, "temperature": 0},
        "keep_alive": "30m",
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{host}/api/generate", data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
            return body.get("response", "")
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def _tool_names(cassette):
    """Every tool name used anywhere in the session — used only to size num_predict and to
    build the fallback substring-match list, NOT as the per-step "available tools" prompt
    (that would leak tools introduced only after the step being predicted — see
    _tools_seen_before)."""
    names = set()
    for step in cassette["steps"]:
        for tc in step["tool_calls"]:
            if tc["name"]:
                names.add(tc["name"])
    return sorted(names)


def _tools_seen_before(steps):
    """cumulative[i] = sorted tool names used in steps[0:i] (strictly before step i).
    Prevents the shadow prompt from listing tools that only appear later in the session —
    that would be lookahead, handing the model information the real agent didn't have yet."""
    cumulative = []
    seen = set()
    for step in steps:
        cumulative.append(sorted(seen))
        for tc in step["tool_calls"]:
            if tc["name"]:
                seen.add(tc["name"])
    return cumulative


def _build_prefix(steps, upto_i, max_chars=PREFIX_TOTAL_CHARS):
    parts = []
    for step in steps[:upto_i]:
        if step["role"] == "assistant":
            note = ""
            if step["tool_calls"]:
                note = " -> called " + ", ".join(tc["name"] for tc in step["tool_calls"])
            parts.append(f"ASSISTANT: {(step['text'] or '')[:PREFIX_MSG_CHARS]}{note}")
        else:
            parts.append(f"USER: {(step['text'] or '')[:PREFIX_MSG_CHARS]}")
    return "\n".join(parts)[-max_chars:]


def _parse_prediction(response, tool_names):
    """Returns (tool_name_or_None, args). None means unparseable, not "wrong" — the
    caller must keep those two apart or the score can't tell a bad guess from no guess."""
    if not response or not response.strip():
        return None, {}
    start, end = response.find("{"), response.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(response[start : end + 1])
            if obj.get("tool"):
                return obj["tool"], obj.get("input", {})
        except json.JSONDecodeError:
            pass
    for name in tool_names:  # fallback: does a known tool name appear in the raw text?
        if name in response:
            return name, {}
    return None, {}


def _systematic_sample(items, n):
    """Systematic sampling over ordinal position — n items spread across the whole list,
    not just the first n (as --limit does). Not random: index i lands at int(i * len/n), so
    it never lands on the final index of the list (the tail end is structurally excluded)."""
    if n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion. Stdlib math only.
    Assumes independent trials — see the Limitations note in the README about why that's
    only an approximation here (steps from one conversation are sequentially dependent)."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z * z / n
    center = phat + z * z / (2 * n)
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (max(0.0, (center - margin) / denom), min(1.0, (center + margin) / denom))


def shadow(path, model=DEFAULT_MODEL, limit=None, sample=None, json_mode=False, host=OLLAMA_HOST):
    cassette = load_cassette(path)
    steps = cassette["steps"]
    tool_names = _tool_names(cassette)
    tools_before = _tools_seen_before(steps)
    num_predict = max(MIN_NUM_PREDICT, (max((len(n) for n in tool_names), default=8)) + 16)

    all_candidates = [s for s in steps if s["role"] == "assistant" and s["tool_calls"]]
    if sample:
        candidates = _systematic_sample(all_candidates, sample)
        sample_method = "systematic"
    elif limit:
        candidates = all_candidates[:limit]  # first N — kept for backward compatibility
        sample_method = "first-N"
    else:
        candidates = all_candidates
        sample_method = "all"

    recorded_distribution = Counter(c["tool_calls"][0]["name"] for c in candidates)

    total = 0
    exact_matches = 0
    unparseable = 0
    arg_sim_total = 0.0
    arg_sim_count = 0  # only counted when the tool name matched — see README
    first_divergence = None
    confusion = {}
    unreachable = False

    for step in candidates:
        actual = step["tool_calls"][0]
        prefix = _build_prefix(steps, step["i"])
        available = tools_before[step["i"]]
        tool_list_str = ", ".join(available) if available else "(none observed yet)"
        prompt = (
            "You are an AI coding agent deciding which tool to call next.\n"
            f"Available tools: {tool_list_str}\n\nConversation so far:\n{prefix}\n\n"
            'Reply with ONLY a JSON object: {"tool": "<name>", "input": {...}}'
        )
        response = ollama_generate(model, prompt, host=host, num_predict=num_predict)
        if response is None:
            unreachable = True
            break
        predicted_name, predicted_args = _parse_prediction(response, tool_names)
        total += 1
        if predicted_name is None:
            unparseable += 1
        elif predicted_name == actual["name"]:
            exact_matches += 1
            actual_s = json.dumps(actual["input"], sort_keys=True, default=str)
            pred_s = json.dumps(predicted_args, sort_keys=True, default=str)
            arg_sim_total += difflib.SequenceMatcher(None, actual_s, pred_s).ratio()
            arg_sim_count += 1
        if predicted_name != actual["name"] and first_divergence is None:
            first_divergence = step["i"]
        key = f"{actual['name']} -> {predicted_name or '(unparseable)'}"
        confusion[key] = confusion.get(key, 0) + 1

    wrong = total - exact_matches - unparseable
    ci_lo, ci_hi = _wilson_ci(exact_matches, total) if total else (0.0, 0.0)

    result = {
        "model": model,
        "sampling_params": {
            "num_predict": num_predict,
            "temperature": 0,
            "think": False,
            "keep_alive": "30m",
            "prefix_msg_chars": PREFIX_MSG_CHARS,
            "prefix_total_chars": PREFIX_TOTAL_CHARS,
        },
        "sample_size": len(candidates),
        "sample_method": sample_method,  # "systematic" = spread by ordinal position, not random; excludes the list's final index
        "recorded_tool_distribution": dict(recorded_distribution.most_common()),
        "steps_scored": total,
        "unparseable": unparseable,
        "wrong": wrong,
        "exact_matches": exact_matches,
        "match_pct": round(100 * exact_matches / total, 1) if total else 0.0,
        "wrong_pct": round(100 * wrong / total, 1) if total else 0.0,
        "unparseable_pct": round(100 * unparseable / total, 1) if total else 0.0,
        "match_pct_of_parseable": (
            round(100 * exact_matches / (total - unparseable), 1) if total - unparseable else None
        ),
        "match_pct_95ci": [round(100 * ci_lo, 1), round(100 * ci_hi, 1)],
        "arg_similarity_pct_matched_only": (
            round(100 * arg_sim_total / arg_sim_count, 1) if arg_sim_count else None
        ),
        "arg_similarity_n": arg_sim_count,
        "first_divergence_step": first_divergence,
        "confusion": sorted(
            ({"transition": k, "count": v} for k, v in confusion.items()),
            key=lambda d: -d["count"],
        ),
        "ollama_unreachable": unreachable,
    }

    if json_mode:
        print(json.dumps(result))
        return result

    if unreachable:
        print(f"Ollama at {host} unreachable — scored {total} step(s) before giving up.")
    print(f"model: {model}  sample: {len(candidates)} steps ({sample_method}, num_predict={num_predict})")
    print(f"recorded tool distribution in sample: {dict(recorded_distribution.most_common(8))}")
    print(f"match: {result['match_pct']}%  wrong: {result['wrong_pct']}%  "
          f"unparseable: {result['unparseable_pct']}%  (these three sum to 100%)")
    print(f"match rate over parseable responses only: {result['match_pct_of_parseable']}%")
    print(f"95% CI on match rate (n={total}, iid approximation): "
          f"{result['match_pct_95ci'][0]}%-{result['match_pct_95ci'][1]}%")
    if arg_sim_count:
        print(f"argument similarity (matched-tool steps only, n={arg_sim_count}): "
              f"{result['arg_similarity_pct_matched_only']}%")
    else:
        print("argument similarity: n/a (no steps had a matching tool name)")
    print(f"first divergence at step: {first_divergence}")
    print("\nconfusion (recorded -> predicted):")
    for row in result["confusion"][:15]:
        print(f"  {row['transition']:40s} x{row['count']}")
    return result
