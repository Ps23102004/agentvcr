"""Plain-assert tests. Run with: python3 test_agentvcr.py
No network: the shadow test monkeypatches ollama_generate instead of hitting Ollama.
"""
import json
import os
import shutil

from agentvcr import cassette, diff, replay, shadow

TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".testtmp")


def _write_jsonl(path, lines):
    with open(path, "w") as f:
        for obj in lines:
            f.write(json.dumps(obj) + "\n")


def _msg(role, content, model=None, usage=None):
    m = {"role": role, "content": content}
    if model:
        m["model"] = model
    if usage:
        m["usage"] = usage
    return m


def _line(t, message, ts):
    return {"type": t, "message": message, "timestamp": ts}


def clean_step(record_line, session):
    session.append(record_line)


def build_clean_transcript():
    """A well-formed 4-line session: user prompt -> assistant Bash call -> tool_result -> final text."""
    return [
        _line("user", _msg("user", "list files, my key is sk-ABCDEFGHIJ1234567890 ghp_ABCDEFGHIJKLMNOPQRSTUV"), "2026-01-01T00:00:00Z"),
        _line("assistant", _msg("assistant", [
            {"type": "text", "text": "I'll list files."},
            {"type": "thinking", "thinking": "the user wants a listing"},
            {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}},
        ], model="claude-sonnet-5", usage={"input_tokens": 10, "output_tokens": 5}), "2026-01-01T00:00:01Z"),
        _line("user", _msg("user", [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "file1.txt\nfile2.txt"},
        ]), "2026-01-01T00:00:02Z"),
        _line("assistant", _msg("assistant", [
            {"type": "text", "text": "Here are your files: file1.txt, file2.txt"},
        ], model="claude-sonnet-5"), "2026-01-01T00:00:03Z"),
    ]


def test_record_and_redact():
    src = os.path.join(TMP, "clean.jsonl")
    out = os.path.join(TMP, "clean_cassette.json")
    _write_jsonl(src, build_clean_transcript())

    c = cassette.record(src, out, full=False, redact=True)
    assert c["step_count"] == 4, c["step_count"]
    assert c["redacted"] is True

    first_step_text = c["steps"][0]["text"]
    assert "sk-ABCDEFGHIJ1234567890" not in first_step_text, "openai-style key leaked into cassette"
    assert "ghp_ABCDEFGHIJKLMNOPQRSTUV" not in first_step_text, "github PAT leaked into cassette"
    assert "[REDACTED:openai_key]" in first_step_text
    assert "[REDACTED:github_pat]" in first_step_text

    # loads back identically from disk
    loaded = cassette.load_cassette(out)
    assert loaded["step_count"] == 4
    print("test_record_and_redact: OK")


def test_record_no_redact_flag():
    src = os.path.join(TMP, "clean.jsonl")
    out = os.path.join(TMP, "unredacted_cassette.json")
    c = cassette.record(src, out, full=False, redact=False)
    assert "sk-ABCDEFGHIJ1234567890" in c["steps"][0]["text"], "no-redact mode should keep raw secrets"
    print("test_record_no_redact_flag: OK")


def test_replay_clean_has_no_orphans():
    out = os.path.join(TMP, "clean_cassette.json")
    c = cassette.load_cassette(out)
    result = replay.check(c)
    assert result["orphans"] == [], result["orphans"]
    assert result["tool_call_total"] == 1
    print("test_replay_clean_has_no_orphans: OK")


def test_replay_detects_orphan_tool_result():
    """Plant a tool_result whose tool_use_id was never recorded as a tool_use."""
    lines = build_clean_transcript()
    # rewrite the tool_result's id to one that doesn't exist anywhere
    lines[2]["message"]["content"][0]["tool_use_id"] = "toolu_NEVER_CALLED"
    src = os.path.join(TMP, "orphan.jsonl")
    out = os.path.join(TMP, "orphan_cassette.json")
    _write_jsonl(src, lines)
    c = cassette.record(src, out)
    result = replay.check(c)
    assert len(result["orphans"]) == 1, result["orphans"]
    assert result["orphans"][0]["tool_result_id"] == "toolu_NEVER_CALLED"
    print("test_replay_detects_orphan_tool_result: OK")


def test_diff_finds_planted_divergence():
    """b diverges from a at step 1: Bash becomes Grep."""
    lines_a = build_clean_transcript()
    lines_b = build_clean_transcript()
    lines_b[1]["message"]["content"][2] = {"type": "tool_use", "id": "toolu_1", "name": "Grep", "input": {"pattern": "x"}}

    src_a, src_b = os.path.join(TMP, "a.jsonl"), os.path.join(TMP, "b.jsonl")
    out_a, out_b = os.path.join(TMP, "a.json"), os.path.join(TMP, "b.json")
    _write_jsonl(src_a, lines_a)
    _write_jsonl(src_b, lines_b)
    cassette.record(src_a, out_a)
    cassette.record(src_b, out_b)

    result = diff.diff(out_a, out_b, json_mode=True)
    assert result["first_divergence"] is not None
    assert result["first_divergence"]["step_a"] == 1
    assert "Bash" in result["tools_that_differ"] or "Grep" in result["tools_that_differ"]
    print("test_diff_finds_planted_divergence: OK")


def test_diff_identical_cassettes_have_no_divergence():
    out = os.path.join(TMP, "clean_cassette.json")
    result = diff.diff(out, out, json_mode=True)
    assert result["first_divergence"] is None
    assert result["match_ratio"] == 1.0
    print("test_diff_identical_cassettes_have_no_divergence: OK")


def test_shadow_with_stubbed_model():
    """No network: monkeypatch ollama_generate so shadow scoring is deterministic."""
    out = os.path.join(TMP, "clean_cassette.json")

    def fake_generate(model, prompt, host=None, timeout=30, num_predict=48):
        return '{"tool": "Bash", "input": {"command": "ls"}}'

    real = shadow.ollama_generate
    shadow.ollama_generate = fake_generate
    try:
        result = shadow.shadow(out, model="stub-model", json_mode=True)
    finally:
        shadow.ollama_generate = real

    assert result["steps_scored"] == 1, result
    assert result["match_pct"] == 100.0, result
    assert result["ollama_unreachable"] is False
    print("test_shadow_with_stubbed_model: OK")


def test_shadow_degrades_when_ollama_down():
    out = os.path.join(TMP, "clean_cassette.json")

    def dead_generate(model, prompt, host=None, timeout=30, num_predict=48):
        return None

    real = shadow.ollama_generate
    shadow.ollama_generate = dead_generate
    try:
        result = shadow.shadow(out, model="stub-model", json_mode=True)
    finally:
        shadow.ollama_generate = real

    assert result["ollama_unreachable"] is True
    print("test_shadow_degrades_when_ollama_down: OK")


def test_shadow_empty_response_is_unparseable_not_wrong():
    """An empty string from the model (e.g. a thinking model with think=True eating its
    whole budget on hidden reasoning) must be counted as 'unparseable', not silently folded
    into 'wrong guess' — those are different failure modes and the score must tell them apart."""
    out = os.path.join(TMP, "clean_cassette.json")

    def empty_generate(model, prompt, host=None, timeout=30, num_predict=48):
        return ""

    real = shadow.ollama_generate
    shadow.ollama_generate = empty_generate
    try:
        result = shadow.shadow(out, model="stub-model", json_mode=True)
    finally:
        shadow.ollama_generate = real

    assert result["ollama_unreachable"] is False
    assert result["steps_scored"] == 1, result
    assert result["unparseable"] == 1, result
    assert result["match_pct"] == 0.0
    print("test_shadow_empty_response_is_unparseable_not_wrong: OK")


def test_shadow_prompt_has_no_lookahead():
    """The 'available tools' list shown to the model must only contain tools already used
    BEFORE the step being predicted — never the tool about to be called (that would hand
    the model the answer) and never a tool that only appears later in the session."""
    out = os.path.join(TMP, "clean_cassette.json")  # single tool-calling step: Bash, at i=1
    captured = {}

    def spy_generate(model, prompt, host=None, timeout=30, num_predict=48):
        captured["prompt"] = prompt
        return '{"tool": "Bash", "input": {}}'

    real = shadow.ollama_generate
    shadow.ollama_generate = spy_generate
    try:
        shadow.shadow(out, model="stub-model", json_mode=True)
    finally:
        shadow.ollama_generate = real

    line = next(l for l in captured["prompt"].splitlines() if l.startswith("Available tools:"))
    assert "Bash" not in line, f"lookahead leak: the tool being predicted appears as available: {line!r}"
    assert "none observed yet" in line, line
    print("test_shadow_prompt_has_no_lookahead: OK")


def test_shadow_rates_sum_to_100_and_ci_is_sane():
    """match_pct + wrong_pct + unparseable_pct must be an exhaustive partition (sums to 100),
    and the reported 95% CI must bracket the point estimate."""
    lines = [
        _line("assistant", _msg("assistant", [
            {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
        ], model="claude-sonnet-5"), "2026-01-01T00:00:00Z"),
        _line("assistant", _msg("assistant", [
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file": "a.txt"}},
        ], model="claude-sonnet-5"), "2026-01-01T00:00:01Z"),
        _line("assistant", _msg("assistant", [
            {"type": "tool_use", "id": "t3", "name": "Grep", "input": {"pattern": "x"}},
        ], model="claude-sonnet-5"), "2026-01-01T00:00:02Z"),
    ]
    src = os.path.join(TMP, "rates.jsonl")
    out = os.path.join(TMP, "rates_cassette.json")
    _write_jsonl(src, lines)
    cassette.record(src, out)

    responses = iter([
        '{"tool": "Bash", "input": {"command": "ls"}}',  # match
        '{"tool": "Edit", "input": {}}',                  # wrong
        '',                                                # unparseable
    ])

    def sequenced_generate(model, prompt, host=None, timeout=30, num_predict=48):
        return next(responses)

    real = shadow.ollama_generate
    shadow.ollama_generate = sequenced_generate
    try:
        result = shadow.shadow(out, model="stub-model", json_mode=True)
    finally:
        shadow.ollama_generate = real

    assert result["steps_scored"] == 3, result
    assert result["exact_matches"] == 1 and result["wrong"] == 1 and result["unparseable"] == 1, result
    total_pct = result["match_pct"] + result["wrong_pct"] + result["unparseable_pct"]
    assert abs(total_pct - 100.0) < 0.5, result  # each rate independently rounded to 1dp
    lo, hi = result["match_pct_95ci"]
    assert lo <= result["match_pct"] <= hi, result
    print("test_shadow_rates_sum_to_100_and_ci_is_sane: OK")


def main():
    if os.path.isdir(TMP):
        shutil.rmtree(TMP)
    os.makedirs(TMP)
    try:
        test_record_and_redact()
        test_record_no_redact_flag()
        test_replay_clean_has_no_orphans()
        test_replay_detects_orphan_tool_result()
        test_diff_finds_planted_divergence()
        test_diff_identical_cassettes_have_no_divergence()
        test_shadow_with_stubbed_model()
        test_shadow_degrades_when_ollama_down()
        test_shadow_empty_response_is_unparseable_not_wrong()
        test_shadow_prompt_has_no_lookahead()
        test_shadow_rates_sum_to_100_and_ci_is_sane()
    finally:
        shutil.rmtree(TMP)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
