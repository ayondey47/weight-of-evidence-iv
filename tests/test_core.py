import math

import pytest

from woe_iv import (
    compute_woe_iv,
    iv_strength,
    woe_categorical,
    woe_numeric,
)


def test_woe_sign_and_formula():
    # Bin A: lots of non-events (low risk) -> positive WOE.
    # Bin B: lots of events (high risk)    -> negative WOE.
    res = compute_woe_iv([("A", 10, 90), ("B", 90, 10)])
    a, b = res.bins
    assert a.woe > 0
    assert b.woe < 0
    # Manual WOE for A.
    dist_n = 90 / 100
    dist_e = 10 / 100
    assert a.woe == pytest.approx(math.log(dist_n / dist_e))


def test_iv_is_sum_of_bin_iv():
    res = compute_woe_iv([("A", 10, 90), ("B", 40, 60), ("C", 90, 10)])
    assert res.information_value == pytest.approx(sum(b.iv for b in res.bins))
    assert res.information_value > 0


def test_no_separation_gives_zero_iv():
    # Identical event rate in both bins -> no information.
    res = compute_woe_iv([("A", 50, 50), ("B", 50, 50)])
    assert res.information_value == pytest.approx(0.0, abs=1e-12)
    for b in res.bins:
        assert b.woe == pytest.approx(0.0, abs=1e-12)


def test_strength_bands():
    assert iv_strength(0.01) == "not predictive"
    assert iv_strength(0.05) == "weak"
    assert iv_strength(0.2) == "medium"
    assert iv_strength(0.4) == "strong"
    assert iv_strength(0.9).startswith("suspicious")


def test_empty_cell_smoothing_is_finite():
    res = compute_woe_iv([("A", 0, 50), ("B", 50, 0)])
    for b in res.bins:
        assert math.isfinite(b.woe)
        assert math.isfinite(b.iv)
    assert res.information_value > 0


def test_event_rate_reported():
    res = compute_woe_iv([("A", 25, 75)])  # single-bin needs both classes overall
    # This will raise because there are no events globally? No: events=25 exists,
    # but non-events only in same bin; both totals > 0, so it's valid.
    assert res.bins[0].event_rate == pytest.approx(0.25)


def test_requires_both_classes():
    with pytest.raises(ValueError):
        compute_woe_iv([("A", 0, 10), ("B", 0, 20)])   # no events at all


def test_numeric_binning_predictive_feature():
    # Feature strongly separates classes: low values -> non-event, high -> event.
    values = list(range(100))
    target = [0 if v < 50 else 1 for v in values]
    res = woe_numeric(values, target, n_bins=5)
    assert res.information_value > 0.5
    # Monotonic-ish: lowest bin positive WOE, highest bin negative WOE.
    assert res.bins[0].woe > res.bins[-1].woe


def test_numeric_validation():
    with pytest.raises(ValueError):
        woe_numeric([1, 2, 3], [0, 1], n_bins=3)       # length mismatch
    with pytest.raises(ValueError):
        woe_numeric([1, 2, 3], [0, 1, 1], n_bins=1)    # too few bins


def test_categorical_woe():
    cats = ["x", "y", "x", "y", "x", "y", "x", "y"]
    target = [0, 1, 0, 1, 0, 1, 0, 0]
    res = woe_categorical(cats, target)
    labels = {b.label for b in res.bins}
    assert labels == {"x", "y"}
    assert res.information_value > 0


def test_categorical_bad_target_raises():
    with pytest.raises(ValueError):
        woe_categorical(["a", "b"], [0, 2])
