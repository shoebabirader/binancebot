import numpy as np
import pandas as pd



import csv
import os
from datetime import datetime

def log_backtest_trade(
    symbol, action, entry_time, entry_price, exit_time, exit_price, amount,
    confidence=None, stop_loss=None, take_profit=None, leverage=None, pnl=None, fee=None
):
    csv_file = 'trades.csv'
    write_header = not os.path.exists(csv_file)
    row = [entry_time, symbol, action, entry_price, amount, confidence, stop_loss, take_profit, leverage, exit_price, exit_time, pnl, fee]
    try:
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(['timestamp','symbol','signal','entry_price','amount','confidence','stop_loss','take_profit','leverage','exit_price','exit_time','pnl','fee'])
            writer.writerow(row)
    except Exception as e:
        print(f"Failed to write backtest trade to CSV: {e}")

def simple_backtest(prices: pd.Series, signals: pd.Series, fee_bps: float = 2.0, symbol: str = "BACKTEST") -> dict:
    """Naive long-only backtest on discrete signals {0,1}.
    Enters on 1, exits on next 0; applies entry+exit fees. Logs every trade to CSV."""
    prices = prices.reindex(signals.index).ffill()
    fee = fee_bps / 10000.0
    pos = 0
    entry_px = 0.0
    entry_time = None
    pnl = []
    trades = 0
    amount = 1.0
    confidence = None
    stop_loss = None
    take_profit = None
    leverage = None
    for t in range(1, len(signals)):
        s_prev, s_now = signals.iloc[t-1], signals.iloc[t]
        px_prev, px_now = prices.iloc[t-1], prices.iloc[t]
        ts_now = signals.index[t]
        if pos == 0 and s_prev == 0 and s_now == 1:
            pos = 1
            entry_px = px_now * (1 + fee)
            entry_time = ts_now
        elif pos == 1 and s_prev == 1 and s_now == 0:
            # exit
            exit_px = px_now * (1 - fee)
            exit_time = ts_now
            ret = (exit_px - entry_px) / entry_px
            pnl.append(ret)
            trades += 1
            log_backtest_trade(
                symbol=symbol,
                action="BUY",
                entry_time=entry_time,
                entry_price=entry_px,
                exit_time=exit_time,
                exit_price=exit_px,
                amount=amount,
                confidence=confidence,
                stop_loss=stop_loss,
                take_profit=take_profit,
                leverage=leverage,
                pnl=ret,
                fee=fee
            )
            pos = 0
            entry_px = 0.0
            entry_time = None
    if pos == 1:
        # close at last
        px_now = prices.iloc[-1]
        ts_now = signals.index[-1]
        exit_px = px_now * (1 - fee)
        exit_time = ts_now
        ret = (exit_px - entry_px) / entry_px
        pnl.append(ret)
        trades += 1
        log_backtest_trade(
            symbol=symbol,
            action="BUY",
            entry_time=entry_time,
            entry_price=entry_px,
            exit_time=exit_time,
            exit_price=exit_px,
            amount=amount,
            confidence=confidence,
            stop_loss=stop_loss,
            take_profit=take_profit,
            leverage=leverage,
            pnl=ret,
            fee=fee
        )
    pnl = np.array(pnl) if pnl else np.array([0.0])
    cum = (1 + pnl).prod() - 1
    avg = pnl.mean() if pnl.size > 0 else 0.0
    std = pnl.std(ddof=1) if pnl.size > 1 else 0.0
    sharpe = (avg / (std + 1e-9)) * np.sqrt(252) if std > 0 else 0.0
    hit = (pnl > 0).mean() if pnl.size > 0 else 0.0
    return {
        'trades': trades,
        'cum_return': float(cum),
        'avg_trade': float(avg),
        'hit_rate': float(hit),
        'sharpe_like': float(sharpe)
    }


