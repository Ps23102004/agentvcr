"""Step-by-step diff of two cassettes: where do two runs (or a run and a replay) diverge?"""
import difflib
import json
import sys

from .cassette import load_cassette

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def _signature(step):
    tools = ",".join(tc["name"] for tc in step["tool_calls"])
    return f"{step['role']}:{tools}"


def diff(path_a, path_b, json_mode=False, color=None):
    a = load_cassette(path_a)["steps"]
    b = load_cassette(path_b)["steps"]
    sig_a = [_signature(s) for s in a]
    sig_b = [_signature(s) for s in b]

    sm = difflib.SequenceMatcher(None, sig_a, sig_b)
    opcodes = sm.get_opcodes()

    first_divergence = None
    tools_differ = set()
    rows = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag != "equal" and first_divergence is None:
            first_divergence = {"step_a": i1, "step_b": j1}
        for step in a[i1:i2] + b[j1:j2]:
            for tc in step["tool_calls"]:
                if tag != "equal":
                    tools_differ.add(tc["name"])
        rows.append({"tag": tag, "a_range": [i1, i2], "b_range": [j1, j2]})

    result = {
        "steps_a": len(a),
        "steps_b": len(b),
        "match_ratio": round(sm.ratio(), 4),
        "first_divergence": first_divergence,
        "tools_that_differ": sorted(tools_differ),
        "opcodes": rows,
    }

    if json_mode:
        print(json.dumps(result))
        return result

    use_color = sys.stdout.isatty() if color is None else color
    for tag, i1, i2, j1, j2 in opcodes:
        for k in range(max(i2 - i1, j2 - j1)):
            line_a = sig_a[i1 + k] if i1 + k < i2 else ""
            line_b = sig_b[j1 + k] if j1 + k < j2 else ""
            if tag == "equal":
                prefix, color_code = " ", ""
            elif line_a and not line_b:
                prefix, color_code = "-", RED
            elif line_b and not line_a:
                prefix, color_code = "+", GREEN
            else:
                prefix, color_code = "~", YELLOW
            text = f"{prefix} a[{i1+k}]={line_a!r:40s} b[{j1+k}]={line_b!r:40s}"
            print(f"{color_code}{text}{RESET}" if use_color else text)

    print(f"\nsteps: a={len(a)} b={len(b)}  match ratio: {result['match_ratio']}")
    if first_divergence:
        print(f"first divergence: a[{first_divergence['step_a']}] / b[{first_divergence['step_b']}]")
    else:
        print("no divergence: cassettes match step for step")
    if tools_differ:
        print(f"tools that differ: {', '.join(sorted(tools_differ))}")
    return result
