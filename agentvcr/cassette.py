"""Parse a Claude Code transcript (.jsonl) into a portable cassette (.json)."""
import hashlib
import json
import os

from .redact import redact_text, redact_value

PREVIEW_LEN = 200


def _text_and_thinking(blocks):
    """Pull concatenated text and total thinking-block length out of a content block list."""
    text_parts = []
    thinking_len = 0
    tool_calls = []
    for b in blocks:
        btype = b.get("type")
        if btype == "text":
            text_parts.append(b.get("text", ""))
        elif btype == "thinking":
            thinking_len += len(b.get("thinking", ""))
        elif btype == "tool_use":
            tool_calls.append(
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input", {})}
            )
    return "\n".join(text_parts), thinking_len, tool_calls


def _tool_result_text(content):
    """tool_result content is either a raw string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                parts.append(b.get("text", ""))
            else:
                parts.append(f"[{b.get('type', 'unknown')} block omitted]")
        return "\n".join(parts)
    return ""


def _extract_tool_results(blocks, full, redact, blob_dir, step_i):
    results = []
    for b in blocks:
        if b.get("type") != "tool_result":
            continue
        text = _tool_result_text(b.get("content"))
        digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
        preview = text[:PREVIEW_LEN]
        if redact:
            preview = redact_text(preview)
        entry = {
            "id": b.get("tool_use_id"),
            "content_sha256": digest,
            "content_len": len(text),
            "content_preview": preview,
            "content_path": None,
        }
        if full and text:
            stored = redact_text(text) if redact else text
            fname = f"step{step_i:06d}_{digest[:12]}.txt"
            with open(os.path.join(blob_dir, fname), "w") as f:
                f.write(stored)
            entry["content_path"] = os.path.join("_blobs", fname)
        results.append(entry)
    return results


def _trim_usage(usage):
    if not usage:
        return None
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    return {k: usage[k] for k in keys if k in usage}


def parse_transcript(path, full=False, redact=True, blob_dir=None):
    """Read a .jsonl transcript and return (steps, stats). Skips malformed lines."""
    steps = []
    skipped = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if obj.get("type") not in ("user", "assistant"):
                continue
            msg = obj.get("message")
            if not msg:
                continue
            content = msg.get("content", "")
            i = len(steps)
            if isinstance(content, str):
                text, thinking_len, tool_calls, tool_results = content, 0, [], []
            else:
                text, thinking_len, tool_calls = _text_and_thinking(content)
                tool_results = _extract_tool_results(content, full, redact, blob_dir, i)
            if redact:
                text = redact_text(text)
                tool_calls = redact_value(tool_calls)
            steps.append(
                {
                    "i": i,
                    "role": msg.get("role"),
                    "model": msg.get("model"),
                    "text": text,
                    "thinking_len": thinking_len,
                    "tool_calls": tool_calls,
                    "tool_results": tool_results,
                    "usage": _trim_usage(msg.get("usage")),
                    "timestamp": obj.get("timestamp"),
                }
            )
    return steps, {"skipped_lines": skipped}


def record(transcript_path, out_path, full=False, redact=True):
    blob_dir = None
    if full:
        blob_dir = os.path.join(os.path.dirname(os.path.abspath(out_path)) or ".", "_blobs")
        os.makedirs(blob_dir, exist_ok=True)
    steps, stats = parse_transcript(transcript_path, full=full, redact=redact, blob_dir=blob_dir)
    cassette = {
        "version": 1,
        "source": os.path.abspath(transcript_path),
        "full": full,
        "redacted": redact,
        "step_count": len(steps),
        "skipped_lines": stats["skipped_lines"],
        "steps": steps,
    }
    with open(out_path, "w") as f:
        json.dump(cassette, f)
    return cassette


def load_cassette(path):
    with open(path) as f:
        return json.load(f)
