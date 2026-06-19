# Weight of Evidence & Information Value

[![tests](https://github.com/ayondey47/weight-of-evidence-iv/actions/workflows/tests.yml/badge.svg)](https://github.com/ayondey47/weight-of-evidence-iv/actions/workflows/tests.yml)

The standard toolkit for building and vetting **credit scorecard** features.
**Weight of Evidence (WOE)** re-expresses each bin of a feature on a log-odds
scale; **Information Value (IV)** summarises how predictive the whole feature is
of a binary target (default, fraud, churn). Pure stdlib — no pandas.

```
WOE_i = ln( (non_events_i / total_non_events) / (events_i / total_events) )
IV    = Σ (dist_non_events_i − dist_events_i) · WOE_i
```

**IV interpretation** (Siddiqi): <0.02 not predictive · 0.02–0.1 weak ·
0.1–0.3 medium · 0.3–0.5 strong · >0.5 suspicious (possible leakage).

## Use it

```bash
python cli.py --demo
python cli.py --csv loans.csv --feature utilisation --target default --numeric --bins 5
python cli.py --csv loans.csv --feature region --target default
```

```python
from woe_iv import woe_numeric, woe_categorical, compute_woe_iv

res = woe_numeric(values, target, n_bins=10)   # quantile-binned numeric feature
print(res.information_value, res.strength)
for b in res.bins:
    print(b.label, b.woe, b.iv, b.event_rate)

# Or from pre-binned (label, events, non_events) counts:
compute_woe_iv([("A", 10, 90), ("B", 90, 10)])
```

An *event* is target = 1 (e.g. default); a *non-event* is target = 0. Positive
WOE bins concentrate non-events (lower risk); negative WOE bins concentrate
events (higher risk). Empty cells are 0.5-smoothed so WOE is always finite.

## Tests

```bash
pytest -q
```

Cover the WOE formula and sign, IV as the sum of bin contributions, the
zero-information case (equal event rates → IV 0), the strength bands, empty-cell
smoothing, and numeric quantile binning on a strongly predictive feature.
Python 3.10 / 3.11 / 3.12. Stdlib only.

---

*Part of a credit-risk modeling portfolio by
[Ayon Dey](https://github.com/ayondey47). MIT licensed.*
