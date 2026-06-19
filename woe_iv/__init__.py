"""Weight of Evidence (WOE) and Information Value (IV) -- the standard toolkit
for building and vetting credit scorecard features.

WOE re-expresses each bin of a feature on a log-odds scale; IV summarises how
predictive the whole feature is of the binary target (e.g. default / fraud)."""

from .core import (
    BinStats,
    WoeResult,
    compute_woe_iv,
    woe_numeric,
    woe_categorical,
    iv_strength,
)

__all__ = [
    "BinStats",
    "WoeResult",
    "compute_woe_iv",
    "woe_numeric",
    "woe_categorical",
    "iv_strength",
]
