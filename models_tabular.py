import numpy as np
from typing import Dict, Any

# Optional imports for boosted trees
try:
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss

from cv import walk_forward_splits

def _get_tabular_model(random_state: int = 42):
    if _HAS_XGB:
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=random_state,
            tree_method='hist'
        )
    # Fallback if xgboost is unavailable
    return GradientBoostingClassifier(random_state=random_state)

def train_evaluate_tabular(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> Dict[str, Any]:
    """Train a tabular baseline with walk-forward CV and report metrics.
    Returns the last-fitted model and aggregated metrics.
    """
    assert X.ndim in (2,3), "X must be 2D (samples, features) or 3D (samples, lookback, features)"
    if X.ndim == 3:
        # pool lookback by mean for tabular snapshot
        X_in = X.mean(axis=1)
    else:
        X_in = X
    y_in = y.reshape(-1)

    n = len(X_in)
    metrics = { 'acc': [], 'f1': [], 'auc': [], 'brier': [] }
    oof_scores = np.zeros(n, dtype=float)
    model = None

    for tr, te in walk_forward_splits(n, n_splits=n_splits, test_size_frac=0.2):
        model = _get_tabular_model()
        model.fit(X_in[tr], y_in[tr])
        prob = model.predict_proba(X_in[te])[:,1]
        pred = (prob >= 0.5).astype(int)
        metrics['acc'].append(accuracy_score(y_in[te], pred))
        metrics['f1'].append(f1_score(y_in[te], pred, zero_division=0))
        try:
            metrics['auc'].append(roc_auc_score(y_in[te], prob))
        except Exception:
            metrics['auc'].append(float('nan'))
        try:
            metrics['brier'].append(brier_score_loss(y_in[te], prob))
        except Exception:
            metrics['brier'].append(float('nan'))
        oof_scores[te] = prob

    summary = { k: float(np.nanmean(v)) if len(v) else float('nan') for k,v in metrics.items() }

    # Advanced ML: Ensemble stacking, hyperparameter tuning, feature importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import StackingClassifier
    from sklearn.model_selection import GridSearchCV

    estimators = []
    if _HAS_XGB:
        estimators.append(('xgb', XGBClassifier(tree_method='hist', random_state=42)))
    estimators.append(('gb', GradientBoostingClassifier(random_state=42)))
    estimators.append(('lr', LogisticRegression(max_iter=1000)))

    stack = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))
    stack.fit(X_in, y_in)

    # Hyperparameter tuning (example for GradientBoosting)
    param_grid = {
        'n_estimators': [100, 300],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05, 0.1]
    }
    grid = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid, cv=3, scoring='f1')
    grid.fit(X_in, y_in)
    best_gb = grid.best_estimator_

    # Feature importance analysis
    feature_importances = None
    if hasattr(best_gb, 'feature_importances_'):
        feature_importances = best_gb.feature_importances_

    return {
        'model': stack,
        'metrics': summary,
        'oof_scores': oof_scores,
        'best_gb': best_gb,
        'feature_importances': feature_importances
    }


