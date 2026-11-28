"""Dev C's Random Forest and Gradient Boosting experiment candidates (Task T5.2).

Owner: Dev C
"""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from src.config import RANDOM_SEED


def random_forest_candidates():
    """Yield (name, model) pairs for tree ensemble experiments.

    Random Forest and HistGradientBoosting are both tree-based and
    invariant to monotonic scaling — callers should pass scaler=None.

    Sweeps depth/leaf regularization on Random Forest to prevent memorizing
    the January 1-second bot burst, plus learning-rate and leaf-complexity
    settings on HistGradientBoosting.
    """
    for max_depth in (8, 12):
        for min_samples_leaf in (20, 50):
            yield f"random_forest_d{max_depth}_leaf{min_samples_leaf}", RandomForestClassifier(
                n_estimators=200,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )

    for learning_rate in (0.03, 0.05, 0.1):
        for max_leaf_nodes, min_samples_leaf in ((15, 50), (31, 20)):
            name = f"hgb_lr{learning_rate:g}_l{max_leaf_nodes}_leaf{min_samples_leaf}"
            yield name, HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=learning_rate,
                max_leaf_nodes=max_leaf_nodes,
                min_samples_leaf=min_samples_leaf,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            )
