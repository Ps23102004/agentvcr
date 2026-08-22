"""Feed a local model the recorded prefix at each step and see if it picks the same next tool.

Perf note: Ollama serializes requests on one model runner, and each call reloads the model
if it isn't already resident — so per-call latency is dominated by load time, not inference,
and running this alongside another local-model job makes every request look pathologically
slow (both are true whether or not the two jobs share a model). keep_alive below keeps the
model resident across this run's own calls; avoid running two model-consuming jobs at once
for anything close to the numbers in the README.
"""
import difflib
import json
import urllib.error
import urllib.request
from collections import Counter

from .cassette import load_cassette

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:e2b-mlx"
NUM_PREDICT = 16  # small models spend the whole budget on hidden reasoning unless think=False


def ollama_generate(model, prompt, host=OLLAMA_HOST, timeout=60):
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
        "options": {"num_predict": NUM_PREDICT, "temperature": 0},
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
    names = set()
    for step in cassette["steps"]:
        for tc in step["tool_calls"]:
            if tc["name"]:
                names.add(tc["name"])
    return sorted(names)


def _build_prefix(steps, upto_i, max_chars=2000):
    parts = []
    for step in steps[:upto_i]:
        if step["role"] == "assistant":
            note = ""
            if step["tool_calls"]:
                note = " -> called " + ", ".join(tc["name"] for tc in step["tool_calls"])
            parts.append(f"ASSISTANT: {(step['text'] or '')[:200]}{note}")
        else:
            parts.append(f"USER: {(step['text'] or '')[:200]}")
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


def _evenly_spaced(items, n):
    """Pick n items spread across the whole list, not just the first n."""
    if n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def shadow(path, model=DEFAULT_MODEL, limit=None, sample=None, json_mode=False, host=OLLAMA_HOST):
    cassette = load_cassette(path)
    steps = cassette["steps"]
    tool_names = _tool_names(cassette)
    tool_list_str = ", ".join(tool_names)

    all_candidates = [s for s in steps if s["role"] == "assistant" and s["tool_calls"]]
    if sample:
        candidates = _evenly_spaced(all_candidates, sample)
    elif limit:
        candidates = all_candidates[:limit]  # first N — kept for backward compatibility
    else:
        candidates = all_candidates

    recorded_distribution = Counter(c["tool_calls"][0]["name"] for c in candidates)

    total = 0
    exact_matches = 0
    unparseable = 0
    arg_sim_total = 0.0
    first_divergence = None
    confusion = {}
    unreachable = False

    for step in candidates:
        actual = step["tool_calls"][0]
        prefix = _build_prefix(steps, step["i"])
        prompt = (
            "You are an AI coding agent deciding which tool to call next.\n"
            f"Available tools: {tool_list_str}\n\nConversation so far:\n{prefix}\n\n"
            'Reply with ONLY a JSON object: {"tool": "<name>", "input": {...}}'
        )
        response = ollama_generate(model, prompt, host=host)
        if response is None:
            unreachable = True
            break
        predicted_name, predicted_args = _parse_prediction(response, tool_names)
        total += 1
        if predicted_name is None:
            unparseable += 1
        elif predicted_name == actual["name"]:
            exact_matches += 1
        if predicted_name != actual["name"] and first_divergence is None:
            first_divergence = step["i"]
        key = f"{actual['name']} -> {predicted_name or '(unparseable)'}"
        confusion[key] = confusion.get(key, 0) + 1

        actual_s = json.dumps(actual["input"], sort_keys=True, default=str)
        pred_s = json.dumps(predicted_args, sort_keys=True, default=str)
        arg_sim_total += difflib.SequenceMatcher(None, actual_s, pred_s).ratio()

    result = {
        "model": model,
        "sample_size": len(candidates),
        "sample_method": "evenly-spaced" if sample else ("first-N" if limit else "all"),
        "recorded_tool_distribution": dict(recorded_distribution.most_common()),
        "steps_scored": total,
        "unparseable": unparseable,
        "exact_tool_match_pct": round(100 * exact_matches / total, 1) if total else 0.0,
        "arg_similarity_pct": round(100 * arg_sim_total / total, 1) if total else 0.0,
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
    print(f"model: {model}  sample: {len(candidates)} steps ({result['sample_method']})")
    print(f"recorded tool distribution in sample: {dict(recorded_distribution.most_common(8))}")
    print(f"exact tool-name match: {result['exact_tool_match_pct']}%  "
          f"(unparseable responses: {unparseable}/{total})")
    print(f"argument similarity:   {result['arg_similarity_pct']}%")
    print(f"first divergence at step: {first_divergence}")
    print("\nconfusion (recorded -> predicted):")
    for row in result["confusion"][:15]:
        print(f"  {row['transition']:40s} x{row['count']}")
    return result
