"""Feed a local model the recorded prefix at each step and see if it picks the same next tool."""
import difflib
import json
import urllib.error
import urllib.request

from .cassette import load_cassette

OLLAMA_HOST = "http://localhost:11434"


def ollama_generate(model, prompt, host=OLLAMA_HOST, timeout=60):
    """POST to /api/generate. Returns the response text, or None if Ollama is unreachable."""
    data = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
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
    if not response:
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


def shadow(path, model="gemma4:e4b-mlx", limit=None, json_mode=False, host=OLLAMA_HOST):
    cassette = load_cassette(path)
    steps = cassette["steps"]
    tool_names = _tool_names(cassette)
    tool_list_str = ", ".join(tool_names)

    candidates = [s for s in steps if s["role"] == "assistant" and s["tool_calls"]]
    if limit:
        candidates = candidates[:limit]

    total = 0
    exact_matches = 0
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
        if predicted_name == actual["name"]:
            exact_matches += 1
        elif first_divergence is None:
            first_divergence = step["i"]
        key = f"{actual['name']} -> {predicted_name or '?'}"
        confusion[key] = confusion.get(key, 0) + 1

        actual_s = json.dumps(actual["input"], sort_keys=True, default=str)
        pred_s = json.dumps(predicted_args, sort_keys=True, default=str)
        arg_sim_total += difflib.SequenceMatcher(None, actual_s, pred_s).ratio()

    result = {
        "model": model,
        "steps_scored": total,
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
    print(f"model: {model}  steps scored: {total}")
    print(f"exact tool-name match: {result['exact_tool_match_pct']}%")
    print(f"argument similarity:   {result['arg_similarity_pct']}%")
    print(f"first divergence at step: {first_divergence}")
    print("\nconfusion (recorded -> predicted):")
    for row in result["confusion"][:15]:
        print(f"  {row['transition']:40s} x{row['count']}")
    return result
