"""Weight of Evidence / Information Value CLI.

    python cli.py --demo
    python cli.py --csv data.csv --feature age --target default --numeric --bins 5
    python cli.py --csv data.csv --feature region --target default
"""
from __future__ import annotations

import argparse
import csv

from woe_iv import woe_categorical, woe_numeric


def _print(res, title):
    print(f"=== {title} ===")
    print(f"  {'bin':28} {'count':>6} {'event%':>7} {'WOE':>8} {'IV':>8}")
    for b in res.bins:
        print(f"  {b.label:28} {b.count:>6} {b.event_rate:>6.1%} {b.woe:>8.3f} {b.iv:>8.4f}")
    print(f"\n  Information Value: {res.information_value:.4f}  ({res.strength})\n")


def _load(path, feature, target):
    vals, tars = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals.append(row[feature])
            tars.append(int(float(row[target])))
    return vals, tars


def _demo():
    # Credit-style example: higher utilisation -> higher default rate.
    util = []
    target = []
    for u in range(0, 100):
        util.append(u)
        # default probability rises with utilisation
        target.append(1 if (u * 0.01) > (0.5 - 0.3 * ((u % 7) / 7.0)) else 0)
    res = woe_numeric(util, target, n_bins=5)
    _print(res, "Numeric feature: credit utilisation (5 quantile bins)")

    region = ["urban", "rural", "suburb"] * 40
    tgt = [1 if (i % 3 == 0) else 0 for i in range(len(region))]
    _print(woe_categorical(region, tgt), "Categorical feature: region")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Weight of Evidence / Information Value")
    parser.add_argument("--csv")
    parser.add_argument("--feature")
    parser.add_argument("--target")
    parser.add_argument("--numeric", action="store_true", help="treat feature as numeric")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)

    if args.demo:
        _demo()
        return
    if args.csv and args.feature and args.target:
        vals, tars = _load(args.csv, args.feature, args.target)
        if args.numeric:
            res = woe_numeric([float(v) for v in vals], tars, args.bins)
        else:
            res = woe_categorical(vals, tars)
        _print(res, f"{args.feature} vs {args.target}")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
