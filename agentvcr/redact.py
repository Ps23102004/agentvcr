"""Secret redaction. On by default everywhere text lands in a cassette."""
import re

# Order matters: specific patterns before the generic hex/base64 catch-alls,
# so a real secret gets a specific label instead of a vague "blob" one.
_PATTERNS = [
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_-]{10,}")),
    ("github_pat", re.compile(r"gh[po]_[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile(r"AKIA[A-Z0-9]{16}")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{10,}")),
    ("hex_blob", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
    ("base64_blob", re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}\b")),
]


def redact_text(text: str) -> str:
    """Replace anything matching a known secret pattern with [REDACTED:label]."""
    if not text:
        return text
    for label, pattern in _PATTERNS:
        text = pattern.sub(f"[REDACTED:{label}]", text)
    return text


def redact_value(value):
    """Recursively redact string values inside dict/list/str, leave other types alone."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    return value
