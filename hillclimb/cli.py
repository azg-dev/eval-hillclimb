"""CLI: python -m hillclimb run --config config.demo.json [--mock] [--key-file PATH]"""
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
    args = parser.parse_args(argv)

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

    log, out_dir = run(config, api_key, mock=args.mock)
    b = log["baseline"]
    print(f"run dir: {out_dir}")
    print(f"baseline train {b['train_mean']:.3f} (noise ±{b['noise_train']:.3f})  "
          f"test {b['test_mean']:.3f} (noise ±{b['noise_test']:.3f})")
    for r in log["rounds"]:
        print(f"round {r['round']}: {r['decision']} - {r['reason']}")
    f = log["final"]
    print(f"final train {f['train_mean']:.3f}  test {f['test_mean']:.3f}  "
          f"requests {f['requests_made']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
