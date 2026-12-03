"""XGBoost experiment candidates (optional dependency, Stage 3 study).

Owner: Dev A / Dev E (study)
"""
from __future__ import annotations

from src.config import RANDOM_SEED

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


def xgboost_available() -> bool:
    """Return True when xgboost is installed in the active environment."""
    return XGBClassifier is not None


def xgboost_candidates(pos_weights: tuple[float, ...] = (1.0, 10.0, 21.0)):
    """Yield (name, model) pairs for regularized XGBoost sweeps.

    Returns an empty generator if ``xgboost`` is not installed.
    """
    if XGBClassifier is None:
        return

    for spw in pos_weights:
        for max_depth, min_child_weight in ((3, 50), (4, 50), (6, 20)):
            name = f"xgb_d{max_depth}_mcw{min_child_weight}_spw{spw:g}"
            yield name, XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=5.0,
                scale_pos_weight=spw,
                max_delta_step=1,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )
