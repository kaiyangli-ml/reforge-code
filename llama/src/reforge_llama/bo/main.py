"""Unified public BO launcher with --setting dispatch."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        description="REFORGE Llama Bayesian optimization launcher.",
        add_help=False,
    )
    parser.add_argument("--setting", choices=["reforge_free", "reforge_assisted"])
    parser.add_argument("-h", "--help", action="store_true")
    ns, rest = parser.parse_known_args()
    if ns.help and ns.setting is None:
        parser.print_help()
        return
    if ns.setting is None:
        parser.error("--setting is required")
    sys.argv = [sys.argv[0], *rest]
    if ns.help:
        sys.argv.append("--help")
    if ns.setting == "reforge_free":
        from reforge_llama.bo.main_reforge_free import main as run
    else:
        from reforge_llama.bo.main_reforge_assisted import main as run
    run()


if __name__ == "__main__":
    main()
