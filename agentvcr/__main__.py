import argparse
import sys

from .cassette import record
from .diff import diff as diff_cmd
from .replay import replay as replay_cmd
from .serve import serve as serve_cmd
from .shadow import DEFAULT_MODEL, shadow as shadow_cmd


def main(argv=None):
    p = argparse.ArgumentParser(prog="agentvcr", description="VCR cassettes for agent runs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_record = sub.add_parser("record", help="convert a transcript into a cassette")
    p_record.add_argument("--from", dest="src", required=True, help="path to a .jsonl transcript")
    p_record.add_argument("-o", "--output", default="cassette.json")
    p_record.add_argument("--full", action="store_true", help="store full tool_result bodies (as separate blob files), not just hash+preview")
    p_record.add_argument("--no-redact", action="store_true", help="disable secret-pattern redaction (on by default)")

    p_replay = sub.add_parser("replay", help="deterministic offline replay + consistency check")
    p_replay.add_argument("cassette")
    p_replay.add_argument("--json", action="store_true")
    p_replay.add_argument("--quiet", action="store_true", help="skip the step-by-step trajectory print")

    p_shadow = sub.add_parser("shadow", help="score a local model's next-tool agreement against the recording")
    p_shadow.add_argument("cassette")
    p_shadow.add_argument("--model", default=DEFAULT_MODEL)
    p_shadow.add_argument("--limit", type=int, default=None, help="score only the first N tool-calling steps")
    p_shadow.add_argument("--sample", type=int, default=None, help="score N steps evenly spread across the whole session (overrides --limit)")
    p_shadow.add_argument("--host", default="http://localhost:11434")
    p_shadow.add_argument("--json", action="store_true")

    p_diff = sub.add_parser("diff", help="step-by-step diff of two cassettes")
    p_diff.add_argument("a")
    p_diff.add_argument("b")
    p_diff.add_argument("--json", action="store_true")
    p_diff.add_argument("--no-color", action="store_true")

    p_serve = sub.add_parser("serve", help="mock Anthropic Messages API that replays a cassette")
    p_serve.add_argument("cassette")
    p_serve.add_argument("--port", type=int, default=8787)

    args = p.parse_args(argv)

    if args.cmd == "record":
        cassette = record(args.src, args.output, full=args.full, redact=not args.no_redact)
        print(f"recorded {cassette['step_count']} steps -> {args.output}")
        return 0

    if args.cmd == "replay":
        result = replay_cmd(args.cassette, json_mode=args.json, quiet=args.quiet)
        return 1 if result["orphans"] else 0

    if args.cmd == "shadow":
        shadow_cmd(args.cassette, model=args.model, limit=args.limit, sample=args.sample, json_mode=args.json, host=args.host)
        return 0

    if args.cmd == "diff":
        color = False if args.no_color else None
        result = diff_cmd(args.a, args.b, json_mode=args.json, color=color)
        return 1 if result["first_divergence"] else 0

    if args.cmd == "serve":
        serve_cmd(args.cassette, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
