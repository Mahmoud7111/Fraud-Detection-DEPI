"""
Two-track decision policy — a product-layer rule, **not** a model.

Motivation
----------
The champion model ranks orders well only when the device/IP has history
(``users_per_device >= 2``). For first-time devices it is close to random
(new-device test PR-AUC 0.0353 vs 3.17% base rate). This module turns that
limitation into an explicit operating rule:

* **Known device** — use the model score: ``review`` above the threshold,
  ``auto_approve`` below it.
* **New device** — do not pretend the score is meaningful: send the order to
  ``step_up`` (3DS / OTP / manual verification), optionally only above a value
  cutoff to control volume.

The rule does not change the score, the champion, ``score_orders()`` or any
contract. It is applied on top of the existing output. ``step_up`` is a label:
Stage A does not integrate a verification provider, so no outcome is recorded.

See ``docs/two_track_policy.md`` for the measured trade-off.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: All decisions this policy can return.
DECISIONS = ("review", "step_up", "auto_approve", "approve_new_device")


def assign_decisions(
    users_per_device,
    risk_score,
    threshold: float,
    purchase_value=None,
    step_up_min_value: float | None = None,
) -> pd.Series:
    """Assign one decision per order.

    Parameters
    ----------
    users_per_device : array-like of int
        Point-in-time count of distinct users seen on the order's device.
        ``>= 2`` means the device has history; ``1`` means a first sighting.
    risk_score : array-like of float
        Output of ``score_orders()``. NaN means "could not score".
    threshold : float
        Champion decision threshold (``models/threshold.json``).
    purchase_value : array-like of float, optional
        Required when ``step_up_min_value`` is set.
    step_up_min_value : float, optional
        If given, new-device orders below this value are ``approve_new_device``
        instead of ``step_up``. If omitted, every new device is ``step_up``.

    Returns
    -------
    pd.Series
        Object series with one of :data:`DECISIONS` per row, same order.
    """
    upd = pd.Series(users_per_device).reset_index(drop=True)
    score = pd.Series(risk_score, dtype="float64").reset_index(drop=True)
    if len(upd) != len(score):
        raise ValueError("users_per_device and risk_score must have the same length")

    known = upd.fillna(0).to_numpy() >= 2
    new = ~known
    # A row that could not be scored must not be auto-approved.
    risky = score.fillna(np.inf).to_numpy() >= threshold

    out = np.empty(len(upd), dtype=object)
    out[known & ~risky] = "auto_approve"
    out[known & risky] = "review"

    if step_up_min_value is None:
        out[new] = "step_up"
    else:
        if purchase_value is None:
            raise ValueError("purchase_value is required when step_up_min_value is set")
        value = pd.Series(purchase_value, dtype="float64").reset_index(drop=True).to_numpy()
        step = new & (value >= step_up_min_value)
        out[step] = "step_up"
        out[new & ~step] = "approve_new_device"

    return pd.Series(out, name="decision")


def summarise_decisions(decisions, y_true=None) -> pd.DataFrame:
    """Count orders (and optionally frauds) per decision.

    Returns a frame indexed by :data:`DECISIONS` with ``n``, ``share`` and, when
    ``y_true`` is supplied, ``frauds``, ``fraud_rate`` and ``share_of_frauds``.
    """
    d = pd.Series(decisions).reset_index(drop=True)
    frame = pd.DataFrame({"decision": d})
    if y_true is not None:
        y = pd.Series(y_true).reset_index(drop=True)
        if len(y) != len(d):
            raise ValueError("decisions and y_true must have the same length")
        frame["class"] = y.astype(int)

    grouped = frame.groupby("decision", observed=True)
    table = pd.Series(grouped.size()).rename("n").to_frame()
    table["share"] = table["n"] / len(frame)
    if y_true is not None:
        table["frauds"] = grouped["class"].sum()
        table["fraud_rate"] = table["frauds"] / table["n"]
        table["share_of_frauds"] = table["frauds"] / frame["class"].sum()
    return table.reindex(list(DECISIONS)).dropna(how="all")
