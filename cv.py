import numpy as np
import pandas as pd
from typing import Iterator, Tuple

def walk_forward_splits(n_samples: int, n_splits: int = 5, test_size_frac: float = 0.2) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generate walk-forward train/test indices for time series.
    Ensures no leakage by using past-only training windows.
    """
    test_size = max(1, int(n_samples * test_size_frac))
    step = max(1, int((n_samples - test_size) / n_splits))
    for start in range(0, n_samples - test_size, step):
        train_end = start + step
        if train_end <= 0:
            continue
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(train_end, min(train_end + test_size, n_samples))
        if len(test_idx) == 0:
            break
        yield train_idx, test_idx


