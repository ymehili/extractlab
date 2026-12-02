"""Command-line interface: ``extractlab {list,attack,arena,detect}``."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from .api import PredictionAPI
from .arena import Experiment, format_table, run_match, run_matrix
from .attacks import ATTACKS
from .data import available_datasets
from .defenses import DEFENSES
from .detection import DiversityMonitor, PradaDetector
from .selection import SELECTORS, select


def _experiment(args) -> Experiment:
    exp = Experiment.from_dataset(args.dataset, budget=args.budget, seed=args.seed)
    print(f"{exp.split.summary()} | victim accuracy {exp.victim_accuracy():.3f}", file=sys.stderr)
    return exp


def cmd_list(args) -> int:
    print("datasets:  ", ", ".join(available_datasets()))
    print("attacks:   ", ", ".join(sorted(ATTACKS)))
    print("defenses:  ", ", ".join(sorted(DEFENSES)))
    print("selection: ", ", ".join(sorted(SELECTORS)))
    print('\nCombine defenses with "+", e.g. --defense "noise:sigma=0.2+flip:rate=0.05"')
    return 0


def cmd_attack(args) -> int:
    exp = _experiment(args)
    kwargs = {"selection": args.selection, "epochs": args.epochs}
    result = run_match(exp, args.attack, args.defense, attack_kwargs=kwargs)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(format_table([result]))
    return 0


def cmd_arena(args) -> int:
    exp = _experiment(args)
    kwargs = {"selection": args.selection, "epochs": args.epochs}
    results = run_matrix(exp, args.attacks, args.defenses, attack_kwargs=kwargs, out=args.out)
    print(format_table(results))
    if args.out:
        print(f"\nfull results written to {args.out}", file=sys.stderr)
    return 0


def cmd_detect(args) -> int:
    exp = _experiment(args)
    pool = exp.split.pool_x
    reference = exp.split.test_x
    rows = []
    for strategy in args.strategies:
        prada = PradaDetector(exp.victim, threshold=args.threshold)
        diversity = DiversityMonitor(reference)
        api = PredictionAPI(exp.victim, budget=args.budget, monitor=prada)
        indices = select(strategy, pool, args.budget, seed=args.seed)
        for start in range(0, len(indices), 50):
            batch = pool[indices[start : start + 50]]
            api.query(batch)
            diversity.observe(batch)
        p, d = prada.report(), diversity.report()
        rows.append((strategy, p.statistic, p.flagged, d.statistic, d.flagged))
    print(f"{'traffic':<10}{'PRADA W':>10}{'flag':>7}{'diversity':>11}{'flag':>7}")
    for name, w, wf, div, df in rows:
        print(f"{name:<10}{w:>10.3f}{str(wf):>7}{div:>11.3f}{str(df):>7}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="extractlab", description="Model extraction attack/defense lab")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--dataset", default="digits", choices=available_datasets())
        p.add_argument("--budget", type=int, default=300, help="query budget")
        p.add_argument("--seed", type=int, default=0)

    def training(p):
        p.add_argument("--selection", default="hybrid", choices=sorted(SELECTORS))
        p.add_argument("--epochs", type=int, default=60)

    sub.add_parser("list", help="show available components").set_defaults(func=cmd_list)

    p = sub.add_parser("attack", help="run one attack against one defense")
    common(p)
    training(p)
    p.add_argument("--attack", default="soft", choices=sorted(ATTACKS))
    p.add_argument("--defense", default="none", help='defense spec, e.g. "flip:rate=0.08"')
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.set_defaults(func=cmd_attack)

    p = sub.add_parser("arena", help="every attack against every defense")
    common(p)
    training(p)
    p.add_argument("--attacks", nargs="+", default=["hard", "soft", "self-training"])
    p.add_argument("--defenses", nargs="+", default=["none", "noise:sigma=0.2", "topk:k=1", "round:decimals=1", "flip:rate=0.08", "reverse-sigmoid"])
    p.add_argument("--out", help="write a JSON report to this path")
    p.set_defaults(func=cmd_arena)

    p = sub.add_parser("detect", help="compare query-selection traffic under detectors")
    common(p)
    p.add_argument("--strategies", nargs="+", default=sorted(SELECTORS))
    p.add_argument("--threshold", type=float, default=0.93)
    p.set_defaults(func=cmd_detect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.set_printoptions(precision=3, suppress=True)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
