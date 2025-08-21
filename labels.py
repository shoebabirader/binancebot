import numpy as np
import pandas as pd

def compute_rolling_volatility(close: pd.Series, window: int = 50) -> pd.Series:
    """Rolling volatility proxy using log-return std.
    Returns annualized-ish by default scale factor sqrt(1), since we use multiples only.
    """
    log_ret = np.log(close).diff()
    vol = log_ret.rolling(window=window, min_periods=window//2).std()
    return vol.fillna(method='bfill')

def triple_barrier(df: pd.DataFrame,
                   pt_mult: float = 1.0,
                   sl_mult: float = 1.0,
                   max_holding: int = 50,
                   vol: pd.Series | None = None,
                   vol_window: int = 50) -> pd.Series:
    """Compute triple-barrier labels for a price series.
    df must contain 'close' (and ideally 'high','low').
    Label: 1 if profit-take hits first, 0 if stop-loss hits first, else direction vs entry at time limit.
    """
    close = df['close']
    if vol is None:
        vol = compute_rolling_volatility(close, window=vol_window)
    vol = vol.reindex(df.index).fillna(method='bfill')
    labels = pd.Series(index=df.index, dtype='int64')

    for i in range(len(df)):
        entry_price = close.iloc[i]
        if np.isnan(entry_price):
            labels.iloc[i] = 0
            continue
        # Price targets based on volatility multiples
        pt = entry_price * (1 + pt_mult * float(vol.iloc[i]))
        sl = entry_price * (1 - sl_mult * float(vol.iloc[i]))
        end_idx = min(i + max_holding, len(df) - 1)
        horizon_slice = df['close'].iloc[i:end_idx+1]
        if (horizon_slice >= pt).any():
            labels.iloc[i] = 1
            continue
        if (horizon_slice <= sl).any():
            labels.iloc[i] = 0
            continue
        # Time barrier: direction
        final_price = close.iloc[end_idx]
        labels.iloc[i] = int(final_price > entry_price)
    return labels.fillna(0).astype('int64')

def metalabel(primary_signal: pd.Series, tb_labels: pd.Series) -> pd.Series:
    """Meta-labeling: only keep primary long signals that succeed under triple-barrier.
    Returns 1 when primary_signal == 1 and tb_labels == 1, else 0.
    """
    primary = primary_signal.reindex(tb_labels.index).fillna(0).astype(int)
    tb = tb_labels.fillna(0).astype(int)
    return ((primary == 1) & (tb == 1)).astype('int64')


