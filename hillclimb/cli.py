"""CLI: python -m hillclimb run --config config.demo.json [--mock] [--key-file PATH]

Chunked runs (shared machines, tight budgets):
    python -m hillclimb run --config config.demo.json \
        --state-file run.state.json --deadline-s 90
Re-run the same command until it prints the summary; state resumes.
"""
import argparse
import json
import os
import sys

from .climb import run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hillclimb")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="run the eval hill-climbing loop")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--key-file", default=None,
                       help="file containing the OpenRouter API key "
                            "(default: OPENROUTER_API_KEY env var)")
    p_run.add_argument("--mock", action="store_true",
                       help="offline plumbing test; no API calls")
    p_run.add_argument("--state-file", default=None,
                       help="checkpoint file for resumable runs")
    p_run.add_argument("--deadline-s", type=float, default=None,
                       help="stop launching new API calls after this many seconds "
                            "and checkpoint (requires --state-file)")
    args = parser.parse_args(argv)

    if args.deadline_s and not args.state_file:
        parser.error("--deadline-s requires --state-file")

    with open(args.config, "r", encoding="utf-8") as fh:
        config = json.load(fh)

    api_key = None
    if not args.mock:
        if args.key_file:
            with open(args.key_file, "r", encoding="utf-8") as fh:
                api_key = fh.read().strip()
        else:
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            parser.error("no API key: set OPENROUTER_API_KEY or pass --key-file")

    log, out_dir, done = run(config, api_key, mock=args.mock,
                             state_path=args.state_file,
                             deadline_s=args.deadline_s)
    if not done:
        print(f"checkpointed at {args.state_file}; run dir will be {out_dir}")
        print("re-run the same command to resume")
        return 0
    b = log["baseline"]
    print(f"run dir: {out_dir}")
    print(f"baseline train {b['train_mean']:.3f} (noise +/-{b['noise_train']:.3f})  "
          f"test {b['test_mean']:.3f} (noise +/-{b['noise_test']:.3f})")
    for r in log["rounds"]:
        print(f"round {r['round']}: {r['decision']} - {r['reason']}")
    f = log["final"]
    print(f"final train {f['train_mean']:.3f}  test {f['test_mean']:.3f}  "
          f"requests {f['requests_made']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
