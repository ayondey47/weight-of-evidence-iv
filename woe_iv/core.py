"""WOE / IV computation.

Convention (the common credit-risk one):

    WOE_i = ln( (non_events_i / total_non_events) / (events_i / total_events) )
    IV_i  = (dist_non_events_i - dist_events_i) * WOE_i
    IV    = sum_i IV_i

where an **event** is the target = 1 outcome (e.g. default or fraud) and a
**non-event** is target = 0. A positive WOE bin concentrates non-events (lower
risk); a negative WOE bin concentrates events (higher risk).

Empty cells are smoothed by 0.5 (a standard adjustment) so WOE never hits
log(0) or divides by zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SMOOTHING = 0.5


@dataclass
class BinStats:
    label: str
    count: int
    events: int
    non_events: int
    dist_events: float
    dist_non_events: float
    woe: float
    iv: float
    event_rate: float


@dataclass
class WoeResult:
    bins: list[BinStats]
    information_value: float

    @property
    def strength(self) -> str:
        return iv_strength(self.information_value)


def iv_strength(iv: float) -> str:
    """Siddiqi's rule-of-thumb interpretation of an Information Value."""
    if iv < 0.02:
        return "not predictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious (possible leakage)"


def compute_woe_iv(counts: list[tuple[str, int, int]]) -> WoeResult:
    """Compute WOE/IV from pre-binned ``(label, events, non_events)`` counts."""
    if not counts:
        raise ValueError("counts must be non-empty")
    total_events = sum(e for _, e, _ in counts)
    total_non = sum(n for _, _, n in counts)
    if total_events == 0 or total_non == 0:
        raise ValueError("target must contain both events and non-events")

    bins: list[BinStats] = []
    iv_total = 0.0
    for label, events, non_events in counts:
        if events < 0 or non_events < 0:
            raise ValueError("counts must be non-negative")
        # Smooth empty cells so the log is always finite.
        e = events if events > 0 else SMOOTHING
        n = non_events if non_events > 0 else SMOOTHING
        dist_e = e / total_events
        dist_n = n / total_non
        woe = math.log(dist_n / dist_e)
        iv = (dist_n - dist_e) * woe
        iv_total += iv
        cnt = events + non_events
        bins.append(BinStats(
            label=label, count=cnt, events=events, non_events=non_events,
            dist_events=events / total_events, dist_non_events=non_events / total_non,
            woe=woe, iv=iv, event_rate=(events / cnt if cnt else 0.0),
        ))
    return WoeResult(bins=bins, information_value=iv_total)


def _quantile_edges(values: list[float], n_bins: int) -> list[float]:
    s = sorted(values)
    edges = []
    for i in range(1, n_bins):
        pos = i / n_bins * (len(s) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(s) - 1)
        frac = pos - lo
        edges.append(s[lo] + (s[hi] - s[lo]) * frac)
    # Deduplicate edges (heavy ties) to avoid empty/degenerate bins.
    uniq = []
    for e in edges:
        if not uniq or e > uniq[-1]:
            uniq.append(e)
    return uniq


def woe_numeric(values, target, n_bins: int = 10) -> WoeResult:
    """Bin a numeric feature into quantiles, then compute WOE/IV."""
    if len(values) != len(target):
        raise ValueError("values and target must be the same length")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    edges = _quantile_edges(list(values), n_bins)

    def bin_index(x):
        for i, edge in enumerate(edges):
            if x <= edge:
                return i
        return len(edges)

    n_groups = len(edges) + 1
    events = [0] * n_groups
    non = [0] * n_groups
    for x, t in zip(values, target):
        idx = bin_index(x)
        if t == 1:
            events[idx] += 1
        elif t == 0:
            non[idx] += 1
        else:
            raise ValueError("target must be 0/1")

    counts = []
    lo_label = "-inf"
    for i in range(n_groups):
        hi_label = f"{edges[i]:.4g}" if i < len(edges) else "+inf"
        counts.append((f"({lo_label}, {hi_label}]", events[i], non[i]))
        lo_label = hi_label
    # Drop genuinely empty bins (can happen with ties).
    counts = [c for c in counts if (c[1] + c[2]) > 0]
    return compute_woe_iv(counts)


def woe_categorical(categories, target) -> WoeResult:
    """Compute WOE/IV for a categorical feature, one bin per category."""
    if len(categories) != len(target):
        raise ValueError("categories and target must be the same length")
    events: dict = {}
    non: dict = {}
    for c, t in zip(categories, target):
        key = str(c)
        events.setdefault(key, 0)
        non.setdefault(key, 0)
        if t == 1:
            events[key] += 1
        elif t == 0:
            non[key] += 1
        else:
            raise ValueError("target must be 0/1")
    counts = [(k, events[k], non[k]) for k in sorted(events)]
    return compute_woe_iv(counts)
