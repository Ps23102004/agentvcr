"""Deterministic offline replay of a cassette. A harness regression test: $0, no network."""
import json
import time

from .cassette import load_cassette


def check(cassette):
    """Walk the recorded steps, verify tool_use/tool_result pairing and ordering."""
    steps = cassette["steps"]
    seen_tool_use_ids = set()
    orphans = []  # tool_result with no prior matching tool_use
    unresolved = []  # tool_use with no later matching tool_result
    pending = {}  # id -> step index of the tool_use that hasn't been resolved yet

    prev_ts = None
    out_of_order = 0
    tool_call_total = 0

    for step in steps:
        for tc in step["tool_calls"]:
            if tc["id"] is not None:
                seen_tool_use_ids.add(tc["id"])
                pending[tc["id"]] = step["i"]
            tool_call_total += 1
        for tr in step["tool_results"]:
            if tr["id"] not in seen_tool_use_ids:
                orphans.append({"step": step["i"], "tool_result_id": tr["id"]})
            else:
                pending.pop(tr["id"], None)
        ts = step.get("timestamp")
        if ts and prev_ts and ts < prev_ts:
            out_of_order += 1
        if ts:
            prev_ts = ts

    unresolved = [{"step": i, "tool_use_id": tid} for tid, i in pending.items()]

    return {
        "step_count": len(steps),
        "tool_call_total": tool_call_total,
        "orphans": orphans,
        "unresolved_tool_use": unresolved,
        "out_of_order_timestamps": out_of_order,
    }


def replay(path, json_mode=False, quiet=False):
    t0 = time.time()
    cassette = load_cassette(path)
    result = check(cassette)
    elapsed = time.time() - t0
    result["replay_seconds"] = round(elapsed, 4)
    result["cost_usd"] = 0.0

    if json_mode:
        print(json.dumps(result))
        return result

    if not quiet:
        for step in cassette["steps"]:
            tools = ",".join(tc["name"] for tc in step["tool_calls"]) or "-"
            text_preview = (step["text"] or "").replace("\n", " ")[:70]
            print(f"[{step['i']:4d}] {step['role']:9s} model={step['model'] or '-':20s} "
                  f"tools={tools:20s} {text_preview}")

    print(f"\nreplayed {result['step_count']} steps in {elapsed:.3f}s for $0.00")
    print(f"tool calls: {result['tool_call_total']}  "
          f"orphan tool_results: {len(result['orphans'])}  "
          f"unresolved tool_use: {len(result['unresolved_tool_use'])}  "
          f"out-of-order timestamps: {result['out_of_order_timestamps']}")
    if result["orphans"]:
        print("FAIL: orphan tool_result(s) found — cassette is not internally consistent")
    else:
        print("OK: every tool_result matches a prior tool_use")
    return result
