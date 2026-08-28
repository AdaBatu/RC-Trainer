from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .errors import ConfigError, GenerationError
from .generator import generate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rc-trainer", description="Generate JSBSim/FlightGear RC aircraft models")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="validate YAML configuration")
    validate.add_argument("config")
    build = sub.add_parser("generate", help="generate aircraft outputs")
    build.add_argument("config")
    build.add_argument("--output", default="output")
    build.add_argument("--run-cfd", action="store_true", help="run Docker/OpenFOAM for AUTO_CFD")
    build.add_argument("--resume-cfd", action="store_true", help="reuse completed AoA rows in an existing CFD CSV")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            cfg = load_config(args.config)
            print(f"Valid {cfg['aero']['mode']} configuration for {cfg['aircraft']['name']}")
        else:
            print(json.dumps(generate(args.config, args.output, args.run_cfd, args.resume_cfd), indent=2))
        return 0
    except (ConfigError, GenerationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

