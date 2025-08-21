import numpy as np
from typing import Tuple

def optimize_threshold(y_true: np.ndarray, y_prob: np.ndarray, buy_only: bool = True) -> Tuple[float, float]:
    """Find threshold that maximizes expected F1 (proxy) or hit-rate.
    Returns (best_threshold, best_metric).
    """
    y_true = y_true.astype(int).reshape(-1)
    y_prob = y_prob.reshape(-1)
    best_t, best_m = 0.5, -1.0
    
    if buy_only:
        # For buy signals: optimize threshold for up moves
        for t in np.linspace(0.3, 0.8, 26):
            pred = (y_prob >= t).astype(int)
            tp = ((pred == 1) & (y_true == 1)).sum()
            fp = ((pred == 1) & (y_true == 0)).sum()
            fn = ((pred == 0) & (y_true == 1)).sum()
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2*precision*recall/(precision+recall+1e-9)
            if f1 > best_m:
                best_m = f1
                best_t = float(t)
    else:
        # For sell signals: optimize threshold for down moves (1 - prob_up)
        # Ensure sell_threshold < 0.5 to avoid impossible conditions
        for t in np.linspace(0.2, 0.5, 16):  # Lower range for sell thresholds
            pred = (y_prob <= t).astype(int)  # Low probability = sell signal
            tp = ((pred == 1) & (y_true == 0)).sum()  # True sell = actual down move
            fp = ((pred == 1) & (y_true == 1)).sum()  # False sell = actual up move
            fn = ((pred == 0) & (y_true == 0)).sum()
            precision = tp / (tp + fp + 1e-9)
            recall = tp / (tp + fn + 1e-9)
            f1 = 2*precision*recall/(precision+recall+1e-9)
            if f1 > best_m:
                best_m = f1
                best_t = float(t)
    
    return best_t, float(best_m)


